#!/usr/bin/env python
"""针对训练好的 DNA LM 为 DNA 候选序列评分（JSONL 输入 / JSONL 输出）。

对每条输入记录，它按 DNA_LM_TRAINING_AGENT_PROMPT.md 中的精确定义
计算：

    log P(candidate | context) = sum_t log P(candidate[t] | context + candidate[:t])

只有 candidate 的碱基参与贡献；context 本身永不参与。繁重的工作位于
`dna_lm` 包中；本脚本只是围绕它的一个轻量、可复现的 CLI（后续供
beam-search 编解码阶段通过 `from dna_lm.scoring import score_continuation`
使用）。

评分 API（在 `dna_lm.scoring` 中实现）：

    from dna_lm.scoring import score_continuation, score_candidates, ScoreResult
    score_continuation(context, candidate, model, tokenizer=None,
                       per_base=False, device=None, strict=False) -> ScoreResult
    score_candidates(context, candidates, model, tokenizer=None,
                     per_base=False, device=None, strict=False) -> List[ScoreResult]
    ScoreResult: .sum_logprob, .mean_logprob, .num_bases, .per_base_logprob, .as_dict()

Checkpoint 加载阶梯（按顺序）：
  1. `dna_lm.training.load_checkpoint(path, device=...)`  -- 模块级便捷
     函数（由训练 agent 集成；返回带 `.model` / `.tokenizer` 的 bundle，
     或 `(ckpt_dict, path)` 元组）；
  2. 包含 `config.json` + `pytorch_model.bin` 的目录：
     `dna_lm.model.CausalDNAModel.from_pretrained(dir)` + 一个 tokenizer
     （同目录下的 `tokenizer.json`，否则 `DNATokenizer()`/`SingleBaseTokenizer`）；
  3. 原始 trainer checkpoint 文件（`format == "dna_lm_checkpoint"`，例如
     `artifacts/checkpoints/<run>/step-000020.pt`）：由
     `ckpt["config"]` + `ckpt["model_state_dict"]` +
     `dna_lm.training.tokenizer_from_checkpoint(ckpt)` 重建。

Context/candidate 语义（由评分模块依 prompt 强制）：
  * 过长的 context 被左截断为最近的 token；
  * 长于一个窗口的 candidate 以滑动窗口方式评分 ——
    不会静默丢弃任何内容（`num_bases` 始终等于 candidate 长度）；
  * 模糊 / 非法字符：默认映射为 N / [UNK] 并计数
    （strict=False）；使用 --strict 时评分器改为抛出异常。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

_STRICT_OK = frozenset("ACGTN")


# ---------------------------------------------------------------------------
# checkpoint / 模型加载
# ---------------------------------------------------------------------------

def _resolve_checkpoint_file(path: str) -> str:
    """将 checkpoint 目录（或文件）映射为实际的 checkpoint 路径。

    运行目录中可能包含多个 `step-*.pt` 文件以及 `latest.pt`；
    优先选择 `latest.pt`，其次选择编号最高的 `step-*.pt`。
    """
    p = Path(path)
    if p.is_file():
        return str(p)
    if p.is_dir():
        for name in ("latest.pt", "checkpoint.pt", "best.pt", "model.pt"):
            cand = p / name
            if cand.is_file():
                return str(cand)
        steps = sorted(p.glob("step-*.pt"))
        if steps:
            return str(steps[-1])
        # 也可能是一个 from_pretrained 目录（config.json + pytorch_model.bin）
        if (p / "config.json").is_file() and (p / "pytorch_model.bin").is_file():
            return str(p)
        raise FileNotFoundError(
            f"--checkpoint 指向目录 {path}，但其中未找到 latest.pt / step-*.pt / "
            f"checkpoint.pt / model.pt，也没有 config.json+pytorch_model.bin"
        )
    raise FileNotFoundError(f"--checkpoint 路径不存在: {path}")


def _model_and_tokenizer_from_ckpt_dict(
    ckpt: Dict[str, Any], device: Optional[str] = None
) -> Tuple[torch.nn.Module, Any]:
    """从原始 `dna_lm_checkpoint` dict 重建 (model, tokenizer)。"""
    from dna_lm.model import CausalDNAModel, DNAConfig  # 延迟导入

    raw_cfg = ckpt.get("config", {}) or {}
    model_cfg = raw_cfg.get("model", raw_cfg) if isinstance(raw_cfg, dict) else {}
    cfg = DNAConfig.from_dict(model_cfg)
    model = CausalDNAModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    if device:
        model.to(device)

    tokenizer = None
    try:
        from dna_lm.training import tokenizer_from_checkpoint

        tokenizer = tokenizer_from_checkpoint(ckpt)
    except Exception:
        tokenizer = None
    if tokenizer is None:
        tokenizer = _default_tokenizer()
    return model, tokenizer


def _model_and_tokenizer_from_dir(
    path: str, device: Optional[str] = None
) -> Tuple[torch.nn.Module, Any]:
    """加载 `from_pretrained` 目录（config.json + pytorch_model.bin）。"""
    from dna_lm.model import CausalDNAModel  # 延迟导入

    model = CausalDNAModel.from_pretrained(path, map_location=device or "cpu")
    if device:
        model.to(device)

    tokenizer = None
    tjson = Path(path) / "tokenizer.json"
    if tjson.is_file():
        try:
            from dna_lm.tokenizer import DNATokenizer

            tokenizer = DNATokenizer.from_json(str(tjson))
        except Exception:
            tokenizer = None
    if tokenizer is None:
        tokenizer = _default_tokenizer()
    return model, tokenizer


def _default_tokenizer():
    try:
        from dna_lm.tokenizer import DNATokenizer

        return DNATokenizer()
    except Exception:
        from dna_lm.scoring import SingleBaseTokenizer  # 回退到默认词表

        return SingleBaseTokenizer()


def _load_bundle(path: str, device: Optional[str]) -> Tuple[torch.nn.Module, Any]:
    """使用 docstring 中记录的加载阶梯加载 (model, tokenizer)。"""
    # 1) 模块级 dna_lm.training.load_checkpoint（集成后契约）
    try:
        from dna_lm.training import load_checkpoint  # type: ignore
    except Exception:
        load_checkpoint = None
    if load_checkpoint is not None:
        try:
            res = load_checkpoint(path, device=device or "auto")
            if isinstance(res, tuple):  # (ckpt_dict, path)
                return _model_and_tokenizer_from_ckpt_dict(res[0], device)
            model = getattr(res, "model", None)
            tokenizer = getattr(res, "tokenizer", None)
            if model is not None:
                return model, tokenizer
        except Exception as exc:
            print(f"[warn] dna_lm.training.load_checkpoint 失败，回退本地加载器: {exc}",
                  file=sys.stderr)

    # 2) from_pretrained 目录
    p = Path(path)
    if p.is_dir() and (p / "config.json").is_file():
        return _model_and_tokenizer_from_dir(str(p), device)

    # 3) 原始 trainer checkpoint 文件
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("format") != "dna_lm_checkpoint":
        raise ValueError(
            f"{path} 不是有效的 dna_lm checkpoint（期望 format=dna_lm_checkpoint "
            f"或 config.json+pytorch_model.bin 目录）"
        )
    return _model_and_tokenizer_from_ckpt_dict(ckpt, device)


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


# ---------------------------------------------------------------------------
# JSONL 辅助函数
# ---------------------------------------------------------------------------

def _read_records(stream) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for lineno, line in enumerate(stream, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"第 {lineno} 行不是合法 JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise SystemExit(f"第 {lineno} 行必须是 JSON 对象: {line[:80]!r}")
        if "candidate" not in obj and "candidates" not in obj:
            raise SystemExit(
                f"第 {lineno} 行缺少 candidate / candidates 字段: {line[:80]!r}"
            )
        if "context" not in obj:
            raise SystemExit(f"第 {lineno} 行缺少 context 字段: {line[:80]!r}")
        records.append(obj)
    return records


def _expand_records(records: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """按记录顺序返回 [(context, candidate)]（candidates 已展平）。"""
    units: List[Tuple[str, str]] = []
    for rec in records:
        ctx = str(rec.get("context", ""))
        if "candidates" in rec:
            for cand in rec["candidates"]:
                units.append((ctx, str(cand)))
        else:
            units.append((ctx, str(rec["candidate"])))
    return units


def _result_to_dict(res: Any, include_per_base: bool) -> Dict[str, Any]:
    """序列化 ScoreResult（优先用其 .as_dict()）；逐碱基键 =
    `per_base_logprob`（本包的规范名称）。"""
    if hasattr(res, "as_dict"):
        d = res.as_dict()
    elif isinstance(res, dict):
        d = dict(res)
    else:
        d = {
            "sum_logprob": getattr(res, "sum_logprob", None),
            "mean_logprob": getattr(res, "mean_logprob", None),
            "num_bases": getattr(res, "num_bases", None),
        }
        pb = getattr(
            res, "per_base_logprob",
            getattr(res, "per_base_logprobs", getattr(res, "per_base", None)),
        )
        if include_per_base:
            d["per_base_logprob"] = pb
    if not include_per_base:
        d.pop("per_base_logprob", None)
        d.pop("per_base", None)
    return d


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="score_dna_candidates.py",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--checkpoint", required=True,
        help="checkpoint 文件 / 运行目录 / from_pretrained 目录（详见 docstring 加载阶梯）",
    )
    p.add_argument("-i", "--input", default=None, help="输入 JSONL 文件（默认 stdin）")
    p.add_argument("-o", "--output", default=None, help="输出 JSONL 文件（默认 stdout）")
    p.add_argument(
        "--device", default="auto",
        help="运行设备（auto|cpu|cuda|cuda:N）；auto 优先 torch.cuda（本机为 DCU）",
    )
    p.add_argument(
        "--strict", action="store_true",
        help="严格模式：非法字符直接报错（默认模糊字符→N、其余→[UNK] 并统计）",
    )
    p.add_argument(
        "--per-base", action="store_true",
        help="在输出中附带逐碱基 log probability（字段 per_base_logprob）",
    )
    p.add_argument(
        "--batch-size", type=int, default=32,
        help="同一 context 的候选分批传给 score_candidates 的块大小（默认 32）",
    )
    p.add_argument(
        "--context-window", type=int, default=None,
        help="可选：在 CLI 层先把 context 左截断为最近 N 个碱基再评分；"
             "缺省时由评分模块按模型 context_length 自行左截断",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    ckpt = _resolve_checkpoint_file(args.checkpoint)
    device = _resolve_device(args.device)

    model, tokenizer = _load_bundle(ckpt, device)
    model.eval()

    # 评分模块函数（dna_lm.scoring），batch API 缺省时回退逐条
    from dna_lm.scoring import score_continuation, score_candidates

    with (open(args.input, "r", encoding="utf-8") if args.input else sys.stdin) as fin:
        records = _read_records(fin)
    if not records:
        print("警告：输入为空，无输出。", file=sys.stderr)
        return 0

    units = _expand_records(records)
    if args.context_window is not None:
        units = [(ctx[-args.context_window:], cand) for ctx, cand in units]

    if args.strict:
        # 评分模块的 strict 参数只在 tokenizer=None 时生效；CLI 始终注入真实
        # tokenizer，因此严格模式在这里显式校验，保证行为明确且可测试。
        texts = [t for u in units for t in (u[0], u[1])]
        bad = sorted({
            ch for text in texts
            for ch in text.upper() if ch not in _STRICT_OK
        })
        if bad:
            raise SystemExit(
                f"strict 模式：检测到非法字符 {bad}（仅允许 A/C/G/T/N）"
            )

    def _score(ctx: str, cands: List[str]):
        try:
            res = score_candidates(
                ctx, cands, model, tokenizer=tokenizer,
                per_base=args.per_base, device=device, strict=args.strict,
            )
            if res is None or len(res) != len(cands):
                raise RuntimeError("score_candidates 返回数量与候选数不一致")
            return res
        except (AttributeError, NotImplementedError):
            return [score_continuation(
                ctx, c, model, tokenizer=tokenizer, per_base=args.per_base,
                device=device, strict=args.strict,
            ) for c in cands]

    # 同一 context 聚成一批；结果按 units 顺序回填
    results: List[Dict[str, Any]] = [None] * len(units)  # type: ignore[list-item]
    groups: Dict[str, List[int]] = {}
    for idx, (ctx, _cand) in enumerate(units):
        groups.setdefault(ctx, []).append(idx)
    for ctx, idxs in groups.items():
        cands = [units[i][1] for i in idxs]
        chunk = []
        for s in range(0, len(cands), args.batch_size):
            chunk.extend(_score(ctx, cands[s:s + args.batch_size]))
        for i, res in zip(idxs, chunk):
            results[i] = _result_to_dict(res, args.per_base)

    out_path = args.output
    fout = open(out_path, "w", encoding="utf-8") if out_path else sys.stdout
    try:
        cursor = 0
        for rec_idx, rec in enumerate(records):
            n_cands = len(rec["candidates"]) if "candidates" in rec else 1
            rec_results = results[cursor:cursor + n_cands]
            cursor += n_cands
            base = {"id": rec.get("id", rec_idx), "context": rec.get("context")}
            if "candidates" in rec:
                out_rec = {
                    **base,
                    "results": [
                        {"candidate": cand, **res}
                        for cand, res in zip(rec["candidates"], rec_results)
                    ],
                }
            else:
                out_rec = {**base, "candidate": rec["candidate"], **rec_results[0]}
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
    finally:
        if fout is not sys.stdout:
            fout.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())

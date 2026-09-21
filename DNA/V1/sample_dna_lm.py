#!/usr/bin/env python
"""从训练好的 DNA LM 采样序列 —— 健全性检查，并非最终编解码器。

使用训练好的单碱基因果 LM，基于可选 prompt 自回归生成新碱基，支持
temperature / top-k / 最大长度 / seed 控制，并报告每条序列的
GC 含量、碱基频率以及最长同聚物游程
（依 DNA_LM_TRAINING_AGENT_PROMPT.md 要求）。

采样器有意保持简单：greedy / temperature / top-k 多项式采样。它*不是*
后续 image→bit→DNA 阶段将使用的确定性可逆编解码器——那个编解码器
不在本项目内。

API 契约（由 `dna_lm` 包实现，见 README §"CLI 假设的 dna_lm 包 API 契约"）：

    model:   dna_lm.model.CausalDNAModel — forward(input_ids) -> obj with .logits
    tokenizer: dna_lm.tokenizer.DNATokenizer（或任何具有相同属性的对象）：
             .encode(text, strict=False) -> list[int],
             .decode(ids, skip_special=False) -> str, .decode_bases(ids) -> str,
             .vocab_size, .pad_token_id/.bos_token_id/.eos_token_id/.unk_token_id
    loading: 参见 score_dna_candidates.py 中的加载阶梯 —— 先尝试
             `dna_lm.training.load_checkpoint`（集成后契约），
             再尝试 `from_pretrained` 目录 / 原始 `dna_lm_checkpoint` 文件。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch


# ---------------------------------------------------------------------------
# 辅助函数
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
        if (p / "config.json").is_file() and (p / "pytorch_model.bin").is_file():
            return str(p)
        raise FileNotFoundError(
            f"--checkpoint 指向目录 {path}，但其中未找到 latest.pt / step-*.pt / "
            f"checkpoint.pt / model.pt，也没有 config.json+pytorch_model.bin"
        )
    raise FileNotFoundError(f"--checkpoint 路径不存在: {path}")


def _default_tokenizer():
    try:
        from dna_lm.tokenizer import DNATokenizer

        return DNATokenizer()
    except Exception:
        from dna_lm.scoring import SingleBaseTokenizer  # 回退到默认词表

        return SingleBaseTokenizer()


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


def _load_bundle(path: str, device: Optional[str]) -> Tuple[torch.nn.Module, Any]:
    """加载 (model, tokenizer)；与 score_dna_candidates.py 使用相同的加载阶梯。"""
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

    p = Path(path)
    if p.is_dir() and (p / "config.json").is_file():
        return _model_and_tokenizer_from_dir(str(p), device)

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("format") != "dna_lm_checkpoint":
        raise ValueError(
            f"{path} 不是有效的 dna_lm checkpoint（期望 format=dna_lm_checkpoint "
            f"或 config.json+pytorch_model.bin 目录）"
        )
    return _model_and_tokenizer_from_ckpt_dict(ckpt, device)


def _token_id(tokenizer: Any, *names: str, default: Optional[int] = None) -> Optional[int]:
    """按任意一种命名风格解析特殊 token id
    （``bos_token_id`` / ``bos_id`` 等）。"""
    for name in names:
        try:
            v = getattr(tokenizer, name)
            if v is not None:
                return int(v)
        except Exception:
            continue
    return default


def _logits_from_model(model, input_ids: torch.Tensor) -> torch.Tensor:
    """从一次模型前向中提取 (B, L, V) logits 张量。"""
    out = model(input_ids)
    if hasattr(out, "logits"):
        return out.logits
    return out


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt_ids: List[int],
    num_seqs: int,
    max_new_bases: int,
    temperature: float,
    top_k: int,
    device: str,
) -> List[List[int]]:
    """生成 `num_seqs` 条长度为 len(prompt)+max_new_bases 的序列。

    返回解码后的 token id 列表（prompt + 生成部分）。对发出 EOS token
    的序列会提前停止生成。
    """
    bos = _token_id(tokenizer, "bos_token_id", "bos_id")
    eos = _token_id(tokenizer, "eos_token_id", "eos_id")
    pad = _token_id(tokenizer, "pad_token_id", "pad_id", default=0)
    max_ctx = int(getattr(getattr(model, "config", None), "context_length", 512))

    if prompt_ids:
        seed_ids = prompt_ids[-max_ctx:]   # 超长 prompt 左截断，保留最近上下文
    elif bos is not None:
        seed_ids = [bos]
    else:
        seed_ids = []

    batch = [list(seed_ids) for _ in range(num_seqs)]
    eos_hit = [False] * num_seqs

    for _ in range(max_new_bases):
        active = [i for i, s in enumerate(batch) if not eos_hit[i]]
        if not active:
            break
        # 滑动窗口：每行最多保留最近 max_ctx 个 token（L <= context_length，
        # 避免模型报错；超出后左端滚动丢弃，与评分模块的策略一致）。
        rows = [batch[i][-max_ctx:] for i in active]
        max_len = max(len(r) for r in rows)
        ids = torch.full((len(active), max_len), pad,
                         dtype=torch.long, device=device)
        for j, r in enumerate(rows):
            ids[j, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)

        logits = _logits_from_model(model, ids)  # [A, L, V]
        next_logits = logits[:, -1, :]           # [A, V]

        if temperature <= 0.0 or (temperature is not None and temperature < 1e-9):
            next_ids = next_logits.argmax(dim=-1)
        else:
            logits_scaled = next_logits / temperature
            if top_k and top_k > 0:
                k = min(top_k, logits_scaled.size(-1))
                topv, _ = logits_scaled.topk(k, dim=-1)
                logits_scaled = logits_scaled.masked_fill(
                    logits_scaled < topv[:, -1:], float("-inf")
                )
            probs = torch.softmax(logits_scaled, dim=-1)
            next_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)

        for j, i in enumerate(active):
            tok = int(next_ids[j].item())
            batch[i].append(tok)
            if eos is not None and tok == eos:
                eos_hit[i] = True

    return batch


def _sequence_stats(seq: str) -> dict:
    """GC 含量（仅 A/C/G/T）、碱基频率以及最长同聚物。"""
    counter = Counter(ch.upper() for ch in seq)
    acgt = sum(counter[b] for b in "ACGT")
    gc = (counter["G"] + counter["C"]) / acgt * 100.0 if acgt else 0.0
    longest = 0
    run = 0
    prev = None
    for ch in seq.upper():
        if ch == prev:
            run += 1
        else:
            run = 1
            prev = ch
        longest = max(longest, run)
    return {
        "length": len(seq),
        "gc_percent": round(gc, 3),
        "base_freqs": {b: counter[b] for b in "ACGTN"},
        "longest_homopolymer": longest,
    }


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sample_dna_lm.py",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--checkpoint", required=True,
                   help="checkpoint 文件或目录（目录时自动寻找 checkpoint.pt/best.pt/last.pt/*.pt）")
    p.add_argument("--prompt", default="",
                   help="生成起始上下文（DNA 字符串，自动转大写；空串用 BOS，若存在）")
    p.add_argument("--num-seqs", type=int, default=4, help="生成序列条数（默认 4）")
    p.add_argument("--max-new-bases", type=int, default=200,
                   help="每条序列最多生成的新碱基数（默认 200）")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="采样温度；0 表示贪心解码（默认 1.0）")
    p.add_argument("--top-k", type=int, default=0,
                   help="top-k 截断，0 表示不启用（默认 0）")
    p.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    p.add_argument("--device", default="auto",
                   help="运行设备（auto|cpu|cuda|cuda:N）；auto 优先 torch.cuda（本机为 DCU）")
    p.add_argument("--max-context-bases", type=int, default=None,
                   help="可选：prompt 左截断为最近 N 个碱基（默认使用完整 prompt）")
    p.add_argument("-o", "--output", default=None,
                   help="可选：把生成结果以 JSONL 写入文件（默认只打印人类可读摘要到 stdout）")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    ckpt = _resolve_checkpoint_file(args.checkpoint)
    model, tokenizer = _load_bundle(ckpt, device)
    model.to(device)
    model.eval()

    torch.manual_seed(args.seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    prompt = args.prompt.upper()
    if args.max_context_bases is not None:
        prompt = prompt[-args.max_context_bases:]
    prompt_ids = tokenizer.encode(prompt) if prompt else []

    sequences = generate(
        model=model,
        tokenizer=tokenizer,
        prompt_ids=prompt_ids,
        num_seqs=args.num_seqs,
        max_new_bases=args.max_new_bases,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )

    rows = []
    for i, ids in enumerate(sequences):
        # 纯 ACGTN 字符串（去掉 BOS/EOS 等特殊 token），供统计与输出
        if hasattr(tokenizer, "decode_bases"):
            seq = tokenizer.decode_bases(ids)
        else:
            try:
                seq = tokenizer.decode(ids, skip_special=True)
            except TypeError:
                seq = tokenizer.decode(ids)
        stats = _sequence_stats(seq)
        rows.append({"seq_index": i, "sequence": seq, **stats})
        print(f"--- sequence {i} ---")
        print(seq[: 120] + ("..." if len(seq) > 120 else ""))
        print(
            f"length={stats['length']} gc={stats['gc_percent']}% "
            f"homopolymer={stats['longest_homopolymer']} "
            f"freqs={stats['base_freqs']}"
        )

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"\nJSONL 已写入: {args.output}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())

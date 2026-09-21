"""DnaScorer 适配器：为 Beam Search 提供批量的 DNA-LM 续接打分。

接口（按项目规范）：：

    class DnaScorer:
        @property
        def context_length(self) -> int: ...

        def score_continuations(
            self, contexts: list[str], candidates: list[str],
        ) -> list[ScoreResult]: ...

其中 ``ScoreResult`` 携带 ``sum_logprob`` / ``mean_logprob`` /
``num_bases``（以及可选的 ``per_base_logprobs``）。

提供两种实现：

* :class:`ReferenceScorer` -- 逐碱基滚动窗口（每个候选碱基一次模型
  forward），数值上简单；作为测试的 ground truth。对碱基
  ``t``，它以 ``context + candidate[:t]`` 最近的 ``W`` 个 token 为条件
  （空 context 回退为 ``[BOS]``，这是本仓库既有约定）。
* :class:`BatchedScorer` -- 每个候选 *step* 一次批量 forward（默认
  候选长度 4）：输入行为 ``last W-4 context tokens + candidate``，
  4 个候选碱基的 log-probabilities 从最后
  4 个 logit 位置读取。与滚动 reference 相比，它**最多少用 4 个最旧的历史碱基**
  （有文档记录的契约）；它从不重复丢失 context，
  也从不把被打分的 token 泄漏进自身输入。

两种 scorer 都以 ``eval()`` / ``torch.no_grad()`` 运行模型，并且只
累积候选 token。BatchedScorer 在 OOM 时自动降低 batch size，
且从不发起逐候选的 GPU 调用。

DNA-LM 按与仓库 CLI 相同的阶梯加载
（``score_dna_candidates.py``）：模块级 ``dna_lm.training.load_checkpoint``
（若存在）-> ``from_pretrained`` 目录 -> 原始 trainer checkpoint
（``format == "dna_lm_checkpoint"``），通过 ``DNAConfig`` +
``tokenizer_from_checkpoint`` 重建。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "ScoreResult",
    "DnaScorer",
    "ReferenceScorer",
    "BatchedScorer",
    "load_dna_lm",
]


@dataclass
class ScoreResult:
    """一个候选在一个 context 下的得分。"""

    sum_logprob: float
    mean_logprob: float
    num_bases: int
    per_base_logprobs: Optional[List[float]] = None

    def as_dict(self) -> Dict:
        d = {
            "sum_logprob": self.sum_logprob,
            "mean_logprob": self.mean_logprob,
            "num_bases": self.num_bases,
        }
        if self.per_base_logprobs is not None:
            d["per_base_logprobs"] = self.per_base_logprobs
        return d


class DnaScorer:
    """抽象 scorer 接口。"""

    @property
    def context_length(self) -> int:
        raise NotImplementedError

    def score_continuations(
        self, contexts: Sequence[str], candidates: Sequence[str]
    ) -> List[ScoreResult]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 模型 / tokenizer 加载
# ---------------------------------------------------------------------------


def _resolve_checkpoint_file(path: str) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    if p.is_dir():
        for name in ("latest.pt", "checkpoint.pt", "best.pt", "model.pt"):
            cand = p / name
            if cand.is_file():
                return cand
        steps = sorted(p.glob("step-*.pt"))
        if steps:
            return steps[-1]
        if (p / "config.json").is_file() and (p / "pytorch_model.bin").is_file():
            return p
        raise FileNotFoundError(
            f"--checkpoint 目录 {path} 中未找到 latest.pt / step-*.pt / config.json"
        )
    raise FileNotFoundError(f"--checkpoint 路径不存在: {path}")


def load_dna_lm(
    path: str, device: Optional[str] = None
) -> Tuple["torch.nn.Module", object, Dict]:
    """为 checkpoint 加载 (model, tokenizer, meta)（见模块 docstring）。"""
    import torch

    from dna_lm.model import CausalDNAModel, DNAConfig

    if device in (None, "auto"):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = device
    resolved = _resolve_checkpoint_file(path)

    # 1) from_pretrained 目录
    if resolved.is_dir():
        model = CausalDNAModel.from_pretrained(str(resolved), map_location=dev)
        tokenizer = None
        tjson = resolved / "tokenizer.json"
        if tjson.is_file():
            try:
                from dna_lm.tokenizer import DNATokenizer

                tokenizer = DNATokenizer.from_json(str(tjson))
            except Exception:  # noqa: BLE001
                tokenizer = None
        if tokenizer is None:
            tokenizer = _default_tokenizer()
        return model, tokenizer, {"path": str(resolved), "kind": "from_pretrained"}

    # 2) 原始 trainer checkpoint
    ckpt = torch.load(resolved, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("format") != "dna_lm_checkpoint":
        raise ValueError(f"{resolved} 不是有效的 dna_lm checkpoint")
    raw_cfg = ckpt.get("config", {}) or {}
    model_cfg = raw_cfg.get("model", raw_cfg) if isinstance(raw_cfg, dict) else {}
    cfg = DNAConfig.from_dict(model_cfg)
    model = CausalDNAModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev)
    tokenizer = None
    try:
        from dna_lm.training import tokenizer_from_checkpoint

        tokenizer = tokenizer_from_checkpoint(ckpt)
    except Exception:  # noqa: BLE001
        tokenizer = None
    if tokenizer is None:
        tokenizer = _default_tokenizer()
    meta = {
        "path": str(resolved),
        "kind": "trainer_checkpoint",
        "global_step": ckpt.get("global_step"),
        "best_val_ce": ckpt.get("best_val_ce"),
        "best_step": ckpt.get("best_step"),
    }
    return model, tokenizer, meta


def _default_tokenizer():
    try:
        from dna_lm.tokenizer import DNATokenizer

        return DNATokenizer()
    except Exception:  # noqa: BLE001
        from dna_lm.scoring import SingleBaseTokenizer

        return SingleBaseTokenizer()


def _resolve_tokenizer(tokenizer):
    if tokenizer is None:
        return _default_tokenizer()
    return tokenizer


# ---------------------------------------------------------------------------
# reference scorer（逐碱基滚动窗口）
# ---------------------------------------------------------------------------


class ReferenceScorer(DnaScorer):
    """逐碱基滚动窗口 scorer：每个候选碱基一次 forward。"""

    def __init__(self, model, tokenizer=None, context_window: Optional[int] = None):
        self.model = model
        self.tokenizer = _resolve_tokenizer(tokenizer)
        model_ctx = int(model.config.context_length)
        self._window = model_ctx if context_window is None else int(context_window)
        if self._window < 4:
            raise ValueError(f"context_window 至少为 4，got {self._window}")

    @property
    def context_length(self) -> int:
        return self._window

    def score_continuations(
        self,
        contexts: Sequence[str],
        candidates: Sequence[str],
        per_base: bool = False,
    ) -> List[ScoreResult]:
        import torch
        import torch.nn.functional as F

        contexts = list(contexts)
        candidates = list(candidates)
        if len(contexts) != len(candidates):
            raise ValueError("contexts 与 candidates 数量不一致")
        if not contexts:
            return []

        dev = next(self.model.parameters()).device
        model = self.model
        tok = self.tokenizer
        bos = int(getattr(tok, "bos_token_id", 1))
        results: List[ScoreResult] = []
        with torch.no_grad():
            model.eval()
            for ctx, cand in zip(contexts, candidates):
                cids = tok.encode(cand)
                prefix = tok.encode(ctx)
                if len(prefix) > self._window:
                    prefix = prefix[-self._window:]
                if not prefix:
                    prefix = [bos]
                history = list(prefix)
                logps: List[float] = []
                for token in cids:
                    window = history[-self._window:]
                    inp = torch.tensor(window, dtype=torch.long, device=dev).unsqueeze(0)
                    logits = model(inp).logits
                    logp = F.log_softmax(logits[0, -1], dim=-1)
                    logps.append(float(logp[token].item()))
                    history.append(token)
                results.append(_make_result(logps, per_base))
        return results


def _make_result(logps: List[float], per_base: bool = False) -> ScoreResult:
    n = len(logps)
    total = sum(logps)
    return ScoreResult(
        sum_logprob=total,
        mean_logprob=total / n if n else 0.0,
        num_bases=n,
        per_base_logprobs=list(logps) if per_base else None,
    )


# ---------------------------------------------------------------------------
# batched scorer（每个候选 step 一次 forward）
# ---------------------------------------------------------------------------


class BatchedScorer(DnaScorer):
    """用于 Beam Search 的批量续接 scorer。

    每个候选 step 一次 forward（默认候选长度 4）：
    ``input = last (W - cand_len) context tokens + candidate``，logits 在
    候选位置读取。与滚动 reference 相比，每个被打分的碱基最多
    少用 ``cand_len - 1`` 个最旧的历史碱基
    （有文档记录的契约；见模块 docstring）。

    在 OOM 时自动降低 ``max_batch`` 并缓存可用的 batch size。
    """

    def __init__(
        self,
        model,
        tokenizer=None,
        context_window: Optional[int] = None,
        max_batch: int = 256,
        strict: bool = True,
    ):
        self.model = model
        self.tokenizer = _resolve_tokenizer(tokenizer)
        model_ctx = int(model.config.context_length)
        self._window = model_ctx if context_window is None else int(context_window)
        if self._window < 4:
            raise ValueError(f"context_window 至少为 4，got {self._window}")
        self._max_batch = int(max_batch)
        self.strict = bool(strict)

    @property
    def context_length(self) -> int:
        return self._window

    def _encode_strict(self, s: str) -> List[int]:
        ids = self.tokenizer.encode(s, strict=self.strict)
        return ids

    def score_continuations(
        self,
        contexts: Sequence[str],
        candidates: Sequence[str],
        per_base: bool = False,
    ) -> List[ScoreResult]:
        import torch
        import torch.nn.functional as F

        contexts = list(contexts)
        candidates = list(candidates)
        if len(contexts) != len(candidates):
            raise ValueError("contexts 与 candidates 数量不一致")
        if not contexts:
            return []

        cand_ids = [self._encode_strict(c) for c in candidates]
        lengths = {len(c) for c in cand_ids}
        if len(lengths) != 1:
            raise ValueError(
                "BatchedScorer 要求所有候选等长（beam search 默认 4 nt）；"
                f"实际长度集合 {sorted(lengths)}"
            )
        cand_len = lengths.pop()
        if cand_len < 1:
            raise ValueError("候选不能为空")

        ctx_ids = [self._encode_strict(c) for c in contexts]
        # 将每个 context 左截断到 W - cand_len；空 context -> [BOS]
        # （本仓库既有约定，与 dna_lm.scoring 相同）。
        # Row = 截断后的 context + candidate；4 个候选的 log-probabilities
        # 都在 _score_batch 的单次 forward 中读取。
        keep = self._window - cand_len
        bos = int(getattr(self.tokenizer, "bos_token_id", 1))
        rows = []
        for c, cand in zip(ctx_ids, cand_ids):
            if len(c) > keep:
                c = c[-keep:]
            if not c:
                c = [bos]
            rows.append(list(c) + list(cand))

        dev = next(self.model.parameters()).device
        model = self.model
        results: List[Optional[ScoreResult]] = [None] * len(candidates)
        with torch.no_grad():
            model.eval()
            batch = min(self._max_batch, len(rows))
            while batch >= 1:
                try:
                    self._score_batch(
                        rows, cand_ids, cand_len, batch, dev, model, F, results, per_base
                    )
                    break
                except torch.cuda.OutOfMemoryError:  # type: ignore[attr-defined]
                    batch = max(1, batch // 2)
                    self._max_batch = batch
                    if batch < 1:
                        raise
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and batch > 1:
                        batch = max(1, batch // 2)
                        self._max_batch = batch
                    else:
                        raise
        return [r for r in results if r is not None]  # type: ignore[misc]

    def _score_batch(self, rows, cand_ids, cand_len, batch, dev, model, F, results, per_base=False):
        import torch

        # 按长度对行分组：模型没有 padding attention mask，因此
        # 左 padding 会注入可见的 [PAD] token（与
        # dna_lm.scoring.score_candidates 同理）。同一组内的所有行对其候选碱基
        # 拥有完全相同的绝对位置。
        #
        # 无目标泄漏位置：候选碱基 t 由位置 (len(ctx) - 1 + t) 的
        # logits 预测，即承载 candidate[:t] 最后一个 token 的位置；
        # 候选 token 本身只是 *target*，
        # 绝不参与对自身打分的预测前缀。
        by_len: Dict[int, List[int]] = {}
        for i, r in enumerate(rows):
            by_len.setdefault(len(r), []).append(i)
        for length, indices in by_len.items():
            for start in range(0, len(indices), batch):
                group = indices[start : start + batch]
                inp = torch.tensor(
                    [rows[i] for i in group], dtype=torch.long, device=dev
                )  # (B, L)
                logits = model(inp).logits  # (B, L, V)
                logp = F.log_softmax(logits, dim=-1)
                base = length - cand_len - 1  # 预测 cand[0] 的位置
                for row_in_group, i in enumerate(group):
                    cand = cand_ids[i]
                    logps = [
                        float(logp[row_in_group, base + t, cand[t]].item())
                        for t in range(cand_len)
                    ]
                    results[i] = _make_result(logps, per_base)


# ---------------------------------------------------------------------------
# CLI 辅助函数（用于测试 / 独立 sanity 检查）
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import json

    p = argparse.ArgumentParser(description="Score contexts/candidates with a DNA LM")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--context-window", type=int, default=None)
    p.add_argument("--max-batch", type=int, default=256)
    p.add_argument("--device", default="auto")
    p.add_argument("--input", type=str, default=None, help="JSONL: {context, candidates[]}")
    args = p.parse_args(argv)

    model, tok, meta = load_dna_lm(args.checkpoint, args.device)
    scorer = BatchedScorer(
        model, tok, context_window=args.context_window, max_batch=args.max_batch
    )
    print(f"# model: {meta}", file=sys.stderr)
    print(f"# context_window: {scorer.context_length}", file=sys.stderr)

    import io

    stream = open(args.input, "r", encoding="utf-8") if args.input else sys.stdin
    out = []
    for line in stream:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        ctx = rec["context"]
        cands = rec["candidates"]
        res = scorer.score_continuations([ctx] * len(cands), cands)
        out.append({"context": ctx, "results": [r.as_dict() for r in res]})
    if args.input:
        stream.close()
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

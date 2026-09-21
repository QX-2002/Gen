"""Order-k Markov scorer（DNA-LM scorer 的无 GPU 替代方案）。

在留出的 T2T reference 区域（chr22）上拟合 k-mer 计数，并计算
该 Markov 模型下的 ``log P(candidate | recent context)`` -- 仅
累积 candidate 碱基，与 Beam Search 使用的 :class:`DnaScorer` 契约一致。
用于可选的 ``markov_beam`` 方法（spec §10/§13）。

平滑：对每个 (context, base) 计数加 ``alpha``（默认 1.0），使任何
candidate 都不会得到 -inf。给定 reference 区域时确定性。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence

from dna_image.scorer import DnaScorer, ScoreResult

__all__ = ["MarkovScorer", "fit_markov_on_region"]

_BASES = "ACGT"


def _all_kmers(k: int) -> List[str]:
    out = [""]
    for _ in range(k):
        out = [p + b for p in out for b in _BASES]
    return out


def fit_markov_on_region(region: str, order: int = 6, alpha: float = 1.0) -> Dict:
    """在 ``region`` 仅含 ACGT 的位置上统计 (context -> next-base)。"""
    seq = "".join(ch for ch in region if ch in _BASES)
    if len(seq) < order + 1:
        raise ValueError("参考区域太短，无法拟合 order-k Markov")
    counts: Dict[str, Dict[str, int]] = {}
    for i in range(order, len(seq)):
        ctx = seq[i - order : i]
        base = seq[i]
        d = counts.setdefault(ctx, {})
        d[base] = d.get(base, 0) + 1
    return {
        "order": order,
        "alpha": alpha,
        "n_contexts": len(counts),
        "counts": counts,
    }


class MarkovScorer(DnaScorer):
    """Order-k Markov 续接 scorer（context_length == k）。"""

    def __init__(self, model: Dict, order: Optional[int] = None):
        if order is None:
            order = int(model.get("order", 6))
        self.order = int(order)
        self.alpha = float(model.get("alpha", 1.0))
        self.counts: Dict[str, Dict[str, int]] = model.get("counts", {})
        self._kmer_set = set(_all_kmers(self.order))

    @property
    def context_length(self) -> int:
        return self.order

    def _logp(self, ctx: str, base: str) -> float:
        import math

        d = self.counts.get(ctx)
        if d is None:
            d = {}
        total = sum(d.values()) + self.alpha * 4
        return math.log((d.get(base, 0) + self.alpha) / total)

    def score_continuations(
        self, contexts: Sequence[str], candidates: Sequence[str], per_base: bool = False
    ) -> List[ScoreResult]:
        import math

        contexts = list(contexts)
        candidates = list(candidates)
        if len(contexts) != len(candidates):
            raise ValueError("contexts 与 candidates 数量不一致")
        results: List[ScoreResult] = []
        for ctx, cand in zip(contexts, candidates):
            logps: List[float] = []
            window = ctx[-self.order :] if ctx else ""
            for base in cand:
                logps.append(self._logp(window, base))
                window = (window + base)[-self.order :]
            results.append(
                ScoreResult(
                    sum_logprob=sum(logps),
                    mean_logprob=sum(logps) / len(logps) if logps else 0.0,
                    num_bases=len(logps),
                    per_base_logprobs=list(logps) if per_base else None,
                )
            )
        return results

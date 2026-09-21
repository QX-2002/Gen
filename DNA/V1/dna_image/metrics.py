"""评估指标：可逆性、效率、DNA 约束、风格。

风格 reference：在**留出**的 T2T
区域（chr22 -- 模型的测试染色体，训练中从未见过）上计算 k-mer 频率 / CpG o/e，因此
风格比较与给 search 打分的模型之间不会循环。
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Sequence

__all__ = [
    "dna_constraint_metrics",
    "kmer_frequencies",
    "js_divergence",
    "kl_divergence_smoothed",
    "cpg_oe",
    "style_metrics",
    "merge_style_reference",
]

_BASES = "ACGT"


def dna_constraint_metrics(dna: str, window: int = 100) -> Dict:
    """DNA 序列上的 GC / homopolymer / 非法碱基指标。"""
    n = len(dna)
    invalid = sum(1 for ch in dna if ch not in _BASES)
    gc_total = dna.count("C") + dna.count("G")
    # 滑动窗口 GC
    win_gc: List[float] = []
    cnt = {"A": 0, "C": 0, "G": 0, "T": 0}
    for i, ch in enumerate(dna):
        if ch in cnt:
            cnt[ch] += 1
        if i >= window:
            old = dna[i - window]
            if old in cnt:
                cnt[old] -= 1
        if i >= window - 1:
            win_gc.append((cnt["C"] + cnt["G"]) / window)
    # homopolymer 连续段
    runs: List[int] = []
    run = 1
    max_run = 1
    for a, b in zip(dna, dna[1:]):
        run = run + 1 if a == b else 1
        max_run = max(max_run, run)
        runs.append(run)
    run_dist = dict(Counter(runs))
    out_of_range = sum(1 for g in win_gc if not (0.40 <= g <= 0.60)) if win_gc else 0
    return {
        "length": n,
        "gc_global": gc_total / n if n else 0.0,
        "gc_window_mean": sum(win_gc) / len(win_gc) if win_gc else 0.0,
        "gc_window_std": (sum((g - sum(win_gc) / len(win_gc)) ** 2 for g in win_gc) / len(win_gc)) ** 0.5 if win_gc else 0.0,
        "gc_window_out_of_40_60": out_of_range,
        "gc_window_out_of_range_frac": out_of_range / len(win_gc) if win_gc else 0.0,
        "max_homopolymer": max_run if n else 0,
        "homopolymer_run_distribution": {str(k): v for k, v in run_dist.items()},
        "invalid_bases": invalid,
        "banned_motif_hits": 0,  # motif 列表是 config 级的；在 search 中计数
    }


def kmer_frequencies(seq: str, k: int, pseudocount: float = 0.0) -> Dict[str, float]:
    """在仅含 ACGT 的位置上统计的平滑 k-mer 频率 dict。"""
    cnt = Counter()
    total = 0
    for i in range(len(seq) - k + 1):
        km = seq[i : i + k]
        if all(ch in _BASES for ch in km):
            cnt[km] += 1
            total += 1
    n_kmers = 4**k
    if total == 0:
        return {km: 0.0 for km in _all_kmers(k)}
    if pseudocount > 0:
        denom = total + pseudocount * n_kmers
        return {km: (cnt[km] + pseudocount) / denom for km in _all_kmers(k)}
    return {km: cnt[km] / total for km in _all_kmers(k)}


def _all_kmers(k: int) -> List[str]:
    if k <= 0:
        return []
    out = [""]
    for _ in range(k):
        out = [p + b for p in out for b in _BASES]
    return out


def kl_divergence_smoothed(p: Dict[str, float], q: Dict[str, float], eps: float = 1e-10) -> float:
    keys = sorted(set(p) | set(q))
    kl = 0.0
    for k in keys:
        pv = max(p.get(k, 0.0), eps)
        qv = max(q.get(k, 0.0), eps)
        kl += pv * math.log(pv / qv)
    return kl


def js_divergence(p: Dict[str, float], q: Dict[str, float], eps: float = 1e-10) -> float:
    keys = sorted(set(p) | set(q))
    m = {k: 0.5 * (max(p.get(k, 0.0), eps) + max(q.get(k, 0.0), eps)) for k in keys}
    return 0.5 * kl_divergence_smoothed(p, m, eps) + 0.5 * kl_divergence_smoothed(q, m, eps)


def cpg_oe(seq: str) -> float:
    """在有效 ACGT 位置上计算的 CpG 观测/期望比。"""
    c = g = cg = dinuc = 0
    for ch in seq:
        if ch in _BASES:
            if ch == "C":
                c += 1
            elif ch == "G":
                g += 1
    for i in range(len(seq) - 1):
        if seq[i] in _BASES and seq[i + 1] in _BASES:
            dinuc += 1
            if seq[i] == "C" and seq[i + 1] == "G":
                cg += 1
    if dinuc == 0 or c == 0 or g == 0:
        return 0.0
    return (cg / dinuc) / ((c / dinuc) * (g / dinuc)) if (c * g) else 0.0


def style_metrics(
    dna: str,
    reference: Optional[Dict[str, object]] = None,
    k_values: Sequence[int] = (1, 2, 3, 4, 6),
) -> Dict:
    """k-mer / JSD / CpG 风格指标；reference = T2T 留出统计。"""
    out: Dict = {}
    for k in k_values:
        f = kmer_frequencies(dna, k, pseudocount=1.0)
        out[f"k{k}_freq"] = f
        if reference is not None:
            ref = reference.get(f"k{k}_freq")
            if ref:
                out[f"jsd_k{k}"] = js_divergence(f, ref)
                out[f"kl_k{k}"] = kl_divergence_smoothed(f, ref)
    out["cpg_oe"] = cpg_oe(dna)
    if reference is not None and "cpg_oe" in reference:
        out["cpg_oe_ref"] = reference["cpg_oe"]
    # 通过 k-mer 熵近似 mean per-base logprob（与模型无关）
    for k in (1, 2, 3):
        f = kmer_frequencies(dna, k)
        ent = -sum(p * math.log(p) for p in f.values() if p > 0)
        out[f"kmer_entropy_k{k}"] = ent
    return out


def markov_nll(seq: str, order: int = 3, reference: Optional[str] = None) -> float:
    """独立评估器：在 ACGT 上的 order-k Markov NLL（nats/base）。

    模型在*reference* T2T 区域（留出）上拟合，从不在
    编码序列上拟合，因此这是一个无偏的风格检查，不会
    与 DNA-LM 共享循环性。
    """
    if reference is None:
        return float("nan")
    ref = "".join(ch for ch in reference if ch in _BASES)
    if len(ref) < (1 << (2 * order)):
        return float("nan")
    ctx_counts: Dict[str, Dict[str, int]] = {}
    for i in range(order, len(ref)):
        ctx = ref[i - order : i]
        base = ref[i]
        d = ctx_counts.setdefault(ctx, {})
        d[base] = d.get(base, 0) + 1
    total = 0.0
    n = 0
    seq = "".join(ch for ch in seq if ch in _BASES)
    for i in range(order, len(seq)):
        ctx = seq[i - order : i]
        base = seq[i]
        d = ctx_counts.get(ctx)
        if not d or base not in d:
            continue
        s = sum(d.values())
        total += math.log(d[base] / s)
        n += 1
    return -total / n if n else float("nan")


def merge_style_reference(
    region: str, k_values: Sequence[int] = (1, 2, 3, 4, 6), pseudocount: float = 1.0
) -> Dict[str, object]:
    """为 T2T 区域字符串预计算 k-mer reference 统计。"""
    ref: Dict[str, object] = {}
    for k in k_values:
        ref[f"k{k}_freq"] = kmer_frequencies(region, k, pseudocount=pseudocount)
    ref["cpg_oe"] = cpg_oe(region)
    ref["gc"] = (region.count("C") + region.count("G")) / len(region) if region else 0.0
    ref["length"] = len(region)
    return ref

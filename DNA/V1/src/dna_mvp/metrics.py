"""生成 DNA 的自然度与分布指标。"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

BASES = "ACGT"


def _clean(sequence: str) -> str:
    return "".join(ch for ch in sequence.upper() if ch in BASES)


def gc_content(sequence: str) -> float:
    seq = _clean(sequence)
    if not seq:
        return 0.0
    return (seq.count("G") + seq.count("C")) / len(seq)


def kmer_counts(sequence: str, k: int) -> Dict[str, int]:
    if k < 1:
        raise ValueError("k must be >= 1")
    seq = _clean(sequence)
    counts: Dict[str, int] = {}
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i + k]
        counts[kmer] = counts.get(kmer, 0) + 1
    return counts


def kmer_frequencies(sequence: str, k: int) -> Dict[str, float]:
    counts = kmer_counts(sequence, k)
    total = sum(counts.values())
    if total == 0:
        return {}
    return {key: value / total for key, value in counts.items()}


def jsd(p: Dict[str, float], q: Dict[str, float], pseudocount: float = 1e-9) -> float:
    """两个未归一化分布之间的 Jensen-Shannon divergence（base 2）。"""
    keys = set(p) | set(q)
    if not keys:
        return 0.0
    pv = np.array([float(p.get(k, 0.0)) + pseudocount for k in keys])
    qv = np.array([float(q.get(k, 0.0)) + pseudocount for k in keys])
    pv /= pv.sum()
    qv /= qv.sum()
    m = 0.5 * (pv + qv)
    kl_p = float(np.sum(pv * (np.log2(pv) - np.log2(m))))
    kl_q = float(np.sum(qv * (np.log2(qv) - np.log2(m))))
    return max(0.0, 0.5 * (kl_p + kl_q))


def kmer_jsd(a: str, b: str, k: int) -> float:
    return jsd(kmer_frequencies(a, k), kmer_frequencies(b, k))


def cpg_observed_expected(sequence: str) -> float:
    seq = _clean(sequence)
    if len(seq) < 2:
        return float("nan")
    observed = seq.count("CG")
    c = seq.count("C")
    g = seq.count("G")
    expected = (c * g) / len(seq) if len(seq) else 0.0
    if expected == 0:
        return float("nan")
    return observed / expected


def homopolymer_distribution(sequence: str, max_len: int = 24) -> Dict[int, float]:
    seq = _clean(sequence)
    lengths: Counter = Counter()
    total = 0
    run = 0
    prev = None
    for ch in seq:
        if ch == prev:
            run += 1
        else:
            if prev is not None:
                lengths[min(run, max_len)] += 1
                total += 1
            run = 1
            prev = ch
    if prev is not None:
        lengths[min(run, max_len)] += 1
        total += 1
    if total == 0:
        return {}
    return {length: count / total for length, count in lengths.items()}


def homopolymer_jsd(a: str, b: str, max_len: int = 24) -> float:
    da = {str(k): v for k, v in homopolymer_distribution(a, max_len).items()}
    db = {str(k): v for k, v in homopolymer_distribution(b, max_len).items()}
    return jsd(da, db)


def window_gc(sequence: str, window: int = 2048, stride: Optional[int] = None) -> List[float]:
    seq = _clean(sequence)
    stride = stride or window
    out = []
    for start in range(0, max(0, len(seq) - window + 1), stride):
        chunk = seq[start:start + window]
        out.append((chunk.count("G") + chunk.count("C")) / len(chunk))
    return out


def low_complexity_fraction(sequence: str, max_period: int = 4, min_repeats: int = 4) -> float:
    """周期 <= max_period 的短串联重复所覆盖位置的比例。"""
    seq = _clean(sequence)
    n = len(seq)
    if n == 0:
        return 0.0
    covered = bytearray(n)
    for period in range(1, max_period + 1):
        unit_len = period * min_repeats
        if unit_len > n:
            continue
        for start in range(n - unit_len + 1):
            unit = seq[start:start + period]
            if seq[start:start + unit_len] == unit * min_repeats:
                for pos in range(start, start + unit_len):
                    covered[pos] = 1
    return sum(covered) / n


def psnr(a, b, data_range: float = 255.0) -> float:
    import numpy as np
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    mse = float(np.mean((arr_a - arr_b) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10((data_range ** 2) / mse)


def ssim(a, b, data_range: float = 255.0, window: int = 7) -> float:
    import numpy as np
    from scipy.ndimage import uniform_filter
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError("SSIM inputs must have the same shape")
    size = int(window)
    mu_a = uniform_filter(arr_a, size=size)
    mu_b = uniform_filter(arr_b, size=size)
    sigma_a = uniform_filter(arr_a * arr_a, size=size) - mu_a * mu_a
    sigma_b = uniform_filter(arr_b * arr_b, size=size) - mu_b * mu_b
    sigma_ab = uniform_filter(arr_a * arr_b, size=size) - mu_a * mu_b
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    denominator = (mu_a ** 2 + mu_b ** 2 + c1) * (sigma_a + sigma_b + c2)
    return float(np.mean(numerator / denominator))


def wasserstein(a: Sequence[float], b: Sequence[float]) -> float:
    from scipy.stats import wasserstein_distance
    if not a or not b:
        return float("nan")
    return float(wasserstein_distance(list(a), list(b)))


def naturalness_report(generated: str, reference: str, *, k_values: Iterable[int] = (1, 2, 3, 4, 6, 8),
                       gc_window: int = 2048, max_homopolymer: int = 24) -> dict:
    gen = _clean(generated)
    ref = _clean(reference)
    report = {
        "generated_bases": len(gen),
        "reference_bases": len(ref),
        "gc_generated": gc_content(gen),
        "gc_reference": gc_content(ref),
        "gc_window_wasserstein": wasserstein(window_gc(gen, gc_window), window_gc(ref, gc_window)),
        "cpg_oe_generated": cpg_observed_expected(gen),
        "cpg_oe_reference": cpg_observed_expected(ref),
        "homopolymer_jsd": homopolymer_jsd(gen, ref, max_homopolymer),
        "low_complexity_generated": low_complexity_fraction(gen),
        "low_complexity_reference": low_complexity_fraction(ref),
        "kmer_jsd": {},
    }
    for k in k_values:
        report["kmer_jsd"][str(k)] = kmer_jsd(gen, ref, int(k))
    gen_h = homopolymer_distribution(gen, max_homopolymer)
    ref_h = homopolymer_distribution(ref, max_homopolymer)
    report["homopolymer_max_run_generated"] = max((int(k) for k in gen_h), default=0)
    report["homopolymer_max_run_reference"] = max((int(k) for k in ref_h), default=0)
    return report


def window_cpg_oe(sequence: str, window: int = 500, stride: Optional[int] = None) -> List[float]:
    seq = _clean(sequence)
    stride = stride or max(1, int(window) // 2)
    out = []
    span = max(0, len(seq) - int(window) + 1)
    for start in range(0, span, stride):
        chunk = seq[start:start + int(window)]
        value = cpg_observed_expected(chunk)
        if value == value:
            out.append(value)
    return out


def quantiles(values: Sequence[float], qs: Iterable[float] = (0.1, 0.5, 0.9)) -> Dict[str, float]:
    arr = np.asarray([float(v) for v in values if v == v], dtype=np.float64)
    if arr.size == 0:
        return {str(q): float("nan") for q in qs}
    return {str(q): float(np.quantile(arr, q)) for q in qs}


def bootstrap_ci(values: Sequence[float], statistic=np.mean, *, n_boot: int = 1000,
                 seed: int = 42, alpha: float = 0.05):
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        idx = rng.integers(0, arr.size, arr.size)
        stats[i] = float(statistic(arr[idx]))
    return tuple(float(x) for x in np.quantile(stats, [alpha / 2, 1 - alpha / 2]))


def naturalness_report2(generated: str, reference: str, *, k_values: Iterable[int] = (1, 2, 3, 4, 6, 8),
                        local_windows: Iterable[int] = (100, 500, 1000), cpg_window: int = 500,
                        max_homopolymer: int = 48) -> dict:
    """完整的 MVP2 自然度面板：GC、local GC、CpG、1-8mer、homopolymer。"""
    gen = _clean(generated)
    ref = _clean(reference)
    report = {
        "generated_bases": len(gen),
        "reference_bases": len(ref),
        "gc_generated": gc_content(gen),
        "gc_reference": gc_content(ref),
        "gc_delta": gc_content(gen) - gc_content(ref),
        "cpg_oe_generated": cpg_observed_expected(gen),
        "cpg_oe_reference": cpg_observed_expected(ref),
        "kmer_jsd": {},
        "local_gc": {},
        "homopolymer_jsd": homopolymer_jsd(gen, ref, max_homopolymer),
        "low_complexity_generated": low_complexity_fraction(gen),
        "low_complexity_reference": low_complexity_fraction(ref),
    }
    for k in k_values:
        report["kmer_jsd"][str(k)] = kmer_jsd(gen, ref, int(k))
    for w in local_windows:
        w = int(w)
        gw = window_gc(gen, w, stride=max(1, w // 2))
        rw = window_gc(ref, w, stride=max(1, w // 2))
        report["local_gc"][str(w)] = {
            "generated_mean": float(np.mean(gw)) if gw else float("nan"),
            "reference_mean": float(np.mean(rw)) if rw else float("nan"),
            "wasserstein": wasserstein(gw, rw),
            "generated_quantiles": quantiles(gw),
            "reference_quantiles": quantiles(rw),
        }
    gcpg = window_cpg_oe(gen, cpg_window)
    gcpr = window_cpg_oe(ref, cpg_window)
    report["local_cpg"] = {
        "window": int(cpg_window),
        "generated_mean": float(np.mean(gcpg)) if gcpg else float("nan"),
        "reference_mean": float(np.mean(gcpr)) if gcpr else float("nan"),
        "wasserstein": wasserstein(gcpg, gcpr),
        "generated_quantiles": quantiles(gcpg),
        "reference_quantiles": quantiles(gcpr),
    }
    gen_h = homopolymer_distribution(gen, max_homopolymer)
    ref_h = homopolymer_distribution(ref, max_homopolymer)
    report["homopolymer_max_run_generated"] = max((int(k) for k in gen_h), default=0)
    report["homopolymer_max_run_reference"] = max((int(k) for k in ref_h), default=0)
    return report


__all__ = [
    "gc_content", "kmer_counts", "kmer_frequencies", "jsd", "kmer_jsd",
    "cpg_observed_expected", "homopolymer_distribution", "homopolymer_jsd",
    "window_gc", "window_cpg_oe", "quantiles", "bootstrap_ci",
    "low_complexity_fraction", "wasserstein", "naturalness_report", "naturalness_report2",
    "psnr", "ssim",
]

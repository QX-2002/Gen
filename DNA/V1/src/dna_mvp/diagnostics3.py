"""MVP3 第 3.2 节的高阶特征族诊断。

沿 MVP3 第 3.2 节列出的特征族，比较真实 T2T host 窗口与生成 / 编码的
DNA：

    1. 1-8mer 频谱 JSD（以及可变长度 k-mer）
    2. 位置条件化的 k-mer
    3. CpG 与 CpG 上下文
    4. homopolymer 延续
    5. 局部 GC 自相关与窗口转移
    6. motif / 重复间距
    7. 字符 n-gram 困惑度
    8. block 起始碱基分布

产生两类证据：

* 每个特征族的描述性差距（JSD / Wasserstein / 分布摘要），
  以及
* 逐特征族的检测器消融：只用某一个特征族的特征训练同一个
  grouped-split HistGradientBoosting 分类器。MVP3 第
  3.2 节明确警告，单凭聚合 JSD 无法判断某个族
  是否泄漏，因此每个族还要由它自己独立的检测器 AUC 来评判。

这里不改变生成器，只做度量。

CLI
---
    python -m dna_mvp.diagnostics3 --dataset <dataset.jsonl> --out <dir> \
        [--drop-prefix N] [--block-len 64] [--skip-classifier]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .metrics import (cpg_observed_expected, gc_content, homopolymer_distribution,
                      jsd, wasserstein, window_gc)

BASES = "ACGT"
GAP_BINS = (1, 2, 3, 4, 6, 11, 21, 51, 101, 10 ** 9)
GC_AUTOCORR_WINDOWS = (100, 250, 500)


# ---------------------------------------------------------------------------
# 基础辅助函数
# ---------------------------------------------------------------------------
def _clean(seq: str) -> str:
    return "".join(ch for ch in seq.upper() if ch in BASES)


def _all_kmers(k: int) -> List[str]:
    out = [""]
    for _ in range(k):
        out = [prefix + b for prefix in out for b in BASES]
    return out


def _kmer_counts(seq: str, k: int) -> Counter:
    seq = _clean(seq)
    return Counter(seq[i:i + k] for i in range(len(seq) - k + 1))


def _normalise(counts: Counter) -> Dict[str, float]:
    total = sum(counts.values())
    if total == 0:
        return {}
    return {key: value / total for key, value in counts.items()}


def aggregate_kmer_freq(seqs: Sequence[str], k: int) -> Dict[str, float]:
    agg: Counter = Counter()
    for seq in seqs:
        agg.update(_kmer_counts(seq, k))
    return _normalise(agg)


def _hist_bins(values: Sequence[float], bins: Sequence[float]) -> Dict[str, float]:
    """在 [bins[i], bins[i+1]) 上的归一化直方图，最后一个 bin 兜底。"""
    edges = list(bins)
    counts = [0] * (len(edges) - 1)
    for v in values:
        placed = False
        for i in range(len(edges) - 1):
            if edges[i] <= v < edges[i + 1]:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    total = sum(counts) or 1
    return {str(i): counts[i] / total for i in range(len(counts))}


# ---------------------------------------------------------------------------
# 逐序列特征提取器（分类器消融）
# ---------------------------------------------------------------------------
def feat_mono_dinuc(seq: str) -> np.ndarray:
    seq = _clean(seq)
    n = max(1, len(seq))
    mono = [seq.count(b) / n for b in BASES]
    di = _normalise(_kmer_counts(seq, 2))
    return np.asarray(mono + [di.get(a + b, 0.0) for a in BASES for b in BASES],
                      dtype=np.float64)


def feat_kmer(seq: str, ks: Sequence[int]) -> np.ndarray:
    out: List[float] = []
    for k in ks:
        freq = _normalise(_kmer_counts(seq, int(k)))
        out.extend(freq.get(kmer, 0.0) for kmer in _all_kmers(int(k)))
    return np.asarray(out, dtype=np.float64)


def feat_pos_kmer(seq: str, k: int = 3, period: int = 3) -> np.ndarray:
    seq = _clean(seq)
    kmers = _all_kmers(k)
    kmers = [key for key in kmers if not key.startswith("N")]
    out: List[float] = []
    for residue in range(period):
        counts: Counter = Counter()
        for i in range(residue, len(seq) - k + 1, period):
            counts[seq[i:i + k]] += 1
        freq = _normalise(counts)
        out.extend(freq.get(key, 0.0) for key in kmers)
    return np.asarray(out, dtype=np.float64)


def _cpg_gaps(seq: str) -> List[int]:
    positions = [i for i in range(len(seq) - 1) if seq[i:i + 2] == "CG"]
    return [b - a for a, b in zip(positions, positions[1:])]


def feat_cpg(seq: str) -> np.ndarray:
    seq = _clean(seq)
    n = max(1, len(seq))
    oe = cpg_observed_expected(seq)
    oe = 0.0 if oe != oe else oe
    c_count = seq.count("C")
    cg = seq.count("CG")
    cpg_per_c = cg / max(1, c_count)
    cpg_per_kb = 1000.0 * cg / n
    ctx: Counter = Counter()
    for i in range(1, len(seq) - 2):
        if seq[i:i + 2] == "CG":
            ctx[seq[i - 1] + "CG" + seq[i + 2]] += 1
    freq = _normalise(ctx)
    gap_hist = _hist_bins(_cpg_gaps(seq), GAP_BINS)
    return np.asarray([oe, cpg_per_c, cpg_per_kb]
                      + [freq.get(a + "CG" + b, 0.0) for a in BASES for b in BASES]
                      + [gap_hist[str(i)] for i in range(len(GAP_BINS) - 1)],
                      dtype=np.float64)


def _runs(seq: str) -> List[int]:
    runs: List[int] = []
    run = 0
    prev = None
    for ch in seq:
        if ch == prev:
            run += 1
        else:
            if prev is not None:
                runs.append(run)
            run = 1
            prev = ch
    if prev is not None:
        runs.append(run)
    return runs


def _continuation(runs: Sequence[int], max_r: int = 8) -> List[float]:
    out = []
    for r in range(1, max_r + 1):
        at_least_r = sum(1 for x in runs if x >= r)
        at_least_r1 = sum(1 for x in runs if x >= r + 1)
        out.append(at_least_r1 / at_least_r if at_least_r else 0.0)
    return out


def feat_homopolymer(seq: str) -> np.ndarray:
    runs = _runs(_clean(seq))
    hist = _hist_bins(runs, list(range(1, 18)) + [10 ** 9])
    cont = _continuation(runs, 8)
    mean_run = float(np.mean(runs)) if runs else 0.0
    max_run = float(max(runs)) if runs else 0.0
    return np.asarray([hist[str(i)] for i in range(len(hist))]
                      + cont + [mean_run, max_run], dtype=np.float64)


def _autocorr(series: Sequence[float], max_lag: int = 3) -> List[float]:
    arr = np.asarray(series, dtype=np.float64)
    if arr.size < max_lag + 2:
        return [0.0] * max_lag
    arr = arr - arr.mean()
    denom = float(np.dot(arr, arr))
    if denom <= 0:
        return [0.0] * max_lag
    return [float(np.dot(arr[:-lag], arr[lag:]) / denom) for lag in range(1, max_lag + 1)]


def feat_gc_autocorr(seq: str) -> np.ndarray:
    seq = _clean(seq)
    out: List[float] = []
    for w in GC_AUTOCORR_WINDOWS:
        series = window_gc(seq, w, stride=max(1, w // 2))
        if len(series) < 2:
            out.extend([0.0] * 20)
            continue
        arr = np.asarray(series, dtype=np.float64)
        deltas = np.abs(np.diff(arr)) if arr.size > 1 else np.zeros(1)
        hist = _hist_bins(arr, [0, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 1.01])
        out.extend([float(arr.mean()), float(arr.std()),
                    float(np.quantile(arr, 0.1)), float(np.quantile(arr, 0.5)),
                    float(np.quantile(arr, 0.9)), float(deltas.mean()),
                    float(deltas.std())]
                   + _autocorr(arr, 3)
                   + [hist[str(i)] for i in range(len(hist))])
    return np.asarray(out, dtype=np.float64)


def feat_motif_spacing(seq: str) -> np.ndarray:
    seq = _clean(seq)
    out: List[float] = []
    for k in (4, 6, 8):
        pos: Dict[str, List[int]] = defaultdict(list)
        for i in range(len(seq) - k + 1):
            pos[seq[i:i + k]].append(i)
        gaps: List[int] = []
        for plist in pos.values():
            gaps.extend(b - a for a, b in zip(plist, plist[1:]))
        hist = _hist_bins(gaps, GAP_BINS)
        if gaps:
            arr = np.asarray(gaps, dtype=np.float64)
            out.extend([float(np.log1p(arr).mean()), float(np.log1p(arr).std()),
                        float((arr <= 20).mean()), float((arr <= 5).mean())])
        else:
            out.extend([0.0, 0.0, 0.0, 0.0])
        out.extend(hist[str(i)] for i in range(len(GAP_BINS) - 1))
    return np.asarray(out, dtype=np.float64)


def feat_header_pos(seq: str, npos: int = 32) -> np.ndarray:
    seq = _clean(seq)
    out = np.zeros((npos, 4), dtype=np.float64)
    for j in range(min(npos, len(seq))):
        ch = seq[j]
        if ch in BASES:
            out[j, BASES.index(ch)] = 1.0
    return out.reshape(-1)


def feat_block_boundary(seq: str, block_len: int = 64, n_blocks: int = 6,
                        head: int = 8, tail: int = 4) -> np.ndarray:
    seq = _clean(seq)
    dim = n_blocks * (head + tail) * 4
    out = np.zeros(dim, dtype=np.float64)
    idx = 0
    for b in range(n_blocks):
        start = b * block_len
        for o in range(head):
            p = start + o
            if 0 <= p < len(seq):
                out[idx + BASES.index(seq[p])] = 1.0
            idx += 4
        for o in range(tail):
            p = start + block_len - 1 - o
            if 0 <= p < len(seq):
                out[idx + BASES.index(seq[p])] = 1.0
            idx += 4
    return out


SEQUENCE_FAMILIES = {
    "mono_dinuc": lambda s: feat_mono_dinuc(s),
    "kmer1_4": lambda s: feat_kmer(s, (1, 2, 3, 4)),
    "kmer5_6": lambda s: feat_kmer(s, (5, 6)),
    "pos_kmer3_p3": lambda s: feat_pos_kmer(s, 3, 3),
    "cpg": lambda s: feat_cpg(s),
    "homopolymer": lambda s: feat_homopolymer(s),
    "gc_autocorr": lambda s: feat_gc_autocorr(s),
    "motif_spacing": lambda s: feat_motif_spacing(s),
    "header_pos": lambda s: feat_header_pos(s),
    "block_boundary": lambda s: feat_block_boundary(s),
}
MODEL_FAMILIES = ("ngram_ppl",)
ALL_FAMILIES = tuple(SEQUENCE_FAMILIES) + MODEL_FAMILIES


# ---------------------------------------------------------------------------
# 字符 n-gram 模型
# ---------------------------------------------------------------------------
class CharNGram:
    """Add-alpha 字符 n-gram 模型（order = 上下文长度 + 1）。"""

    def __init__(self, order: int, alpha: float = 0.5):
        self.order = int(order)
        self.alpha = float(alpha)
        self.counts: Dict[str, Counter] = defaultdict(Counter)
        self.totals: Counter = Counter()

    def fit(self, seqs: Sequence[str]) -> "CharNGram":
        for seq in seqs:
            seq = _clean(seq)
            for i in range(len(seq)):
                ctx = seq[max(0, i - self.order + 1):i]
                self.counts[ctx][seq[i]] += 1
                self.totals[ctx] += 1
        return self

    def nll(self, seq: str) -> float:
        seq = _clean(seq)
        if not seq:
            return 0.0
        total = 0.0
        for i in range(len(seq)):
            ctx = seq[max(0, i - self.order + 1):i]
            counts = self.counts.get(ctx, {})
            n = self.totals.get(ctx, 0)
            p = (counts.get(seq[i], 0) + self.alpha) / (n + self.alpha * 4)
            total += -math.log2(p)
        return total / len(seq)

    def perplexity(self, seq: str) -> float:
        return 2.0 ** self.nll(seq)


def feat_ngram_cross(seq: str, models: Dict[int, CharNGram]) -> np.ndarray:
    vals = [models[o].nll(seq) for o in sorted(models)]
    if len(vals) >= 2:
        vals.append(vals[-1] - vals[0])
    return np.asarray(vals, dtype=np.float64)


# ---------------------------------------------------------------------------
# 描述性特征族差距
# ---------------------------------------------------------------------------
def describe_families(gen: Sequence[str], ref: Sequence[str], *, block_len: int = 64,
                      k_max: int = 8, top_k: int = 8) -> dict:
    gen = [_clean(s) for s in gen]
    ref = [_clean(s) for s in ref]
    out: dict = {"n_gen": len(gen), "n_ref": len(ref)}

    # --- 1. 1-8mer 频谱 ------------------------------------------------
    spectrum = {}
    for k in range(1, k_max + 1):
        pg = aggregate_kmer_freq(gen, k)
        pr = aggregate_kmer_freq(ref, k)
        keys = set(pg) | set(pr)
        l1 = float(sum(abs(pg.get(x, 0.0) - pr.get(x, 0.0)) for x in keys))
        diffs = sorted(keys, key=lambda x: -abs(pg.get(x, 0.0) - pr.get(x, 0.0)))[:top_k]
        spectrum["k%d" % k] = {
            "jsd": jsd(pg, pr), "l1": l1, "n_observed": len(keys),
            "top_gaps": [{"kmer": x, "gen": pg.get(x, 0.0), "ref": pr.get(x, 0.0),
                          "diff": pg.get(x, 0.0) - pr.get(x, 0.0)} for x in diffs],
        }
    out["kmer_spectrum_1_8"] = spectrum

    # --- 2. 位置条件化的 k-mer -----------------------------------
    pos_cond = {}
    for label, period, k in (("mod3_k3", 3, 3), ("mod%d_k2" % block_len, block_len, 2)):
        per_residue = {}
        for residue in range(period):
            cg: Counter = Counter()
            cr: Counter = Counter()
            for seq in gen:
                for i in range(residue, len(seq) - k + 1, period):
                    cg[seq[i:i + k]] += 1
            for seq in ref:
                for i in range(residue, len(seq) - k + 1, period):
                    cr[seq[i:i + k]] += 1
            per_residue[str(residue)] = jsd(_normalise(cg), _normalise(cr))
        pos_cond[label] = {"period": period, "k": k,
                           "mean_jsd": float(np.mean(list(per_residue.values()))),
                           "per_residue_jsd": per_residue}
    out["position_conditioned_kmer"] = pos_cond

    # --- 3. CpG 与 CpG 上下文 -------------------------------------------
    def _oe(seqs):
        vals = [cpg_observed_expected(s) for s in seqs]
        vals = [v for v in vals if v == v]
        return vals

    def _ctx_freq(seqs):
        c: Counter = Counter()
        for seq in seqs:
            for i in range(1, len(seq) - 2):
                if seq[i:i + 2] == "CG":
                    c[seq[i - 1] + "CG" + seq[i + 2]] += 1
        return _normalise(c)

    gen_oe, ref_oe = _oe(gen), _oe(ref)
    gen_gaps = [g for s in gen for g in _cpg_gaps(s)]
    ref_gaps = [g for s in ref for g in _cpg_gaps(s)]
    out["cpg"] = {
        "cpg_oe_gen_mean": float(np.mean(gen_oe)) if gen_oe else float("nan"),
        "cpg_oe_ref_mean": float(np.mean(ref_oe)) if ref_oe else float("nan"),
        "cpg_oe_gen_std": float(np.std(gen_oe)) if gen_oe else float("nan"),
        "cpg_oe_ref_std": float(np.std(ref_oe)) if ref_oe else float("nan"),
        "cpg_context_jsd": jsd(_ctx_freq(gen), _ctx_freq(ref)),
        "cpg_context_gen": _ctx_freq(gen),
        "cpg_context_ref": _ctx_freq(ref),
        "cpg_gap_jsd": jsd(_hist_bins(gen_gaps, GAP_BINS), _hist_bins(ref_gaps, GAP_BINS)),
        "cpg_gap_gen_mean": float(np.mean(gen_gaps)) if gen_gaps else float("nan"),
        "cpg_gap_ref_mean": float(np.mean(ref_gaps)) if ref_gaps else float("nan"),
        "cpg_per_kb_gen": 1000.0 * sum(s.count("CG") for s in gen) / max(1, sum(len(s) for s in gen)),
        "cpg_per_kb_ref": 1000.0 * sum(s.count("CG") for s in ref) / max(1, sum(len(s) for s in ref)),
    }

    # --- 4. homopolymer 延续 --------------------------------------
    gen_runs = [r for s in gen for r in _runs(s)]
    ref_runs = [r for s in ref for r in _runs(s)]
    gen_cont = _continuation(gen_runs, 8)
    ref_cont = _continuation(ref_runs, 8)
    out["homopolymer"] = {
        "run_length_jsd": jsd(_hist_bins(gen_runs, list(range(1, 18)) + [10 ** 9]),
                              _hist_bins(ref_runs, list(range(1, 18)) + [10 ** 9])),
        "continuation_gen": gen_cont, "continuation_ref": ref_cont,
        "continuation_max_abs_gap": float(np.max(np.abs(np.asarray(gen_cont) - np.asarray(ref_cont)))),
        "max_run_gen": int(max(gen_runs)) if gen_runs else 0,
        "max_run_ref": int(max(ref_runs)) if ref_runs else 0,
        "mean_run_gen": float(np.mean(gen_runs)) if gen_runs else 0.0,
        "mean_run_ref": float(np.mean(ref_runs)) if ref_runs else 0.0,
    }

    # --- 5. 局部 GC 自相关 / 窗口转移 ------------------
    gc_auto = {}
    for w in GC_AUTOCORR_WINDOWS:
        gs = [x for s in gen for x in window_gc(s, w, stride=max(1, w // 2))]
        rs = [x for s in ref for x in window_gc(s, w, stride=max(1, w // 2))]
        gd = [abs(b - a) for s in gen for a, b in zip(
            window_gc(s, w, stride=max(1, w // 2)), window_gc(s, w, stride=max(1, w // 2))[1:])]
        rd = [abs(b - a) for s in ref for a, b in zip(
            window_gc(s, w, stride=max(1, w // 2)), window_gc(s, w, stride=max(1, w // 2))[1:])]
        gc_auto["w%d" % w] = {
            "gen_mean": float(np.mean(gs)) if gs else float("nan"),
            "ref_mean": float(np.mean(rs)) if rs else float("nan"),
            "gen_std": float(np.std(gs)) if gs else float("nan"),
            "ref_std": float(np.std(rs)) if rs else float("nan"),
            "window_wasserstein": wasserstein(gs, rs),
            "delta_gen_mean": float(np.mean(gd)) if gd else float("nan"),
            "delta_ref_mean": float(np.mean(rd)) if rd else float("nan"),
            "delta_jsd": jsd(_hist_bins(gd, [0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.01]),
                             _hist_bins(rd, [0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.01])),
            "autocorr_gen": _autocorr(gs, 4), "autocorr_ref": _autocorr(rs, 4),
        }
    out["local_gc_autocorr"] = gc_auto

    # --- 6. motif / 重复间距 ----------------------------------------
    motif = {}
    for k in (6, 8):
        gg, rg = [], []
        for seq in gen:
            pos: Dict[str, List[int]] = defaultdict(list)
            for i in range(len(seq) - k + 1):
                pos[seq[i:i + k]].append(i)
            for plist in pos.values():
                gg.extend(b - a for a, b in zip(plist, plist[1:]))
        for seq in ref:
            pos = defaultdict(list)
            for i in range(len(seq) - k + 1):
                pos[seq[i:i + k]].append(i)
            for plist in pos.values():
                rg.extend(b - a for a, b in zip(plist, plist[1:]))
        motif["k%d" % k] = {
            "gap_jsd": jsd(_hist_bins(gg, GAP_BINS), _hist_bins(rg, GAP_BINS)),
            "gen_gap_mean": float(np.mean(gg)) if gg else float("nan"),
            "ref_gap_mean": float(np.mean(rg)) if rg else float("nan"),
            "gen_repeat_rate": len(gg) / max(1, sum(len(s) for s in gen)),
            "ref_repeat_rate": len(rg) / max(1, sum(len(s) for s in ref)),
        }
    out["motif_spacing"] = motif

    # --- 7. 字符 n-gram 困惑度 -----------------------------------
    ngram = {}
    ref_model = {o: CharNGram(o).fit(ref) for o in (1, 3, 5)}
    gen_model = {o: CharNGram(o).fit(gen) for o in (1, 3, 5)}
    for o in (1, 3, 5):
        gen_nll = float(np.mean([ref_model[o].nll(s) for s in gen]))
        ref_nll = float(np.mean([ref_model[o].nll(s) for s in ref]))
        ref_on_gen = float(np.mean([gen_model[o].nll(s) for s in ref]))
        gen_on_gen = float(np.mean([gen_model[o].nll(s) for s in gen]))
        ngram["order%d" % o] = {
            "ref_model_on_gen_ce": gen_nll, "ref_model_on_ref_ce": ref_nll,
            "gen_model_on_ref_ce": ref_on_gen, "gen_model_on_gen_ce": gen_on_gen,
            "ref_model_gap": gen_nll - ref_nll,
        }
    out["char_ngram_perplexity"] = ngram

    # --- 8. block 起始碱基分布 ---------------------------------
    def _pos_base_dist(seqs, positions):
        dist = {str(p): Counter() for p in positions}
        for seq in seqs:
            for p in positions:
                if 0 <= p < len(seq):
                    dist[str(p)][seq[p]] += 1
        return {p: _normalise(c) for p, c in dist.items()}

    def _tv(pa, pb):
        return 0.5 * sum(abs(pa.get(b, 0.0) - pb.get(b, 0.0)) for b in BASES)

    abs_positions = list(range(16))
    gd = _pos_base_dist(gen, abs_positions)
    rd = _pos_base_dist(ref, abs_positions)
    block_positions = sorted({b * block_len + o for b in range(6) for o in range(8)})
    gb = _pos_base_dist(gen, block_positions)
    rb = _pos_base_dist(ref, block_positions)
    out["block_start_base_distribution"] = {
        "absolute_tv": {str(p): _tv(gd[str(p)], rd[str(p)]) for p in abs_positions},
        "absolute_gen": {str(p): gd[str(p)] for p in abs_positions},
        "absolute_ref": {str(p): rd[str(p)] for p in abs_positions},
        "block_tv_mean": float(np.mean([_tv(gb[str(p)], rb[str(p)]) for p in block_positions])),
        "block_tv": {str(p): _tv(gb[str(p)], rb[str(p)]) for p in block_positions},
        "block_len": int(block_len),
    }
    return out


# ---------------------------------------------------------------------------
# 逐特征族检测器消融
# ---------------------------------------------------------------------------
def family_ablation(gen: Sequence[str], ref: Sequence[str], groups: Sequence,
                    *, seed: int = 42, test_fraction: float = 0.3,
                    val_fraction: float = 0.2, families: Sequence[str] = ALL_FAMILIES,
                    block_len: int = 64, max_iter: int = 100,
                    ngram_orders: Sequence[int] = (1, 3, 5)) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from .detector import bootstrap_auc_ci, classification_metrics, grouped_split

    seqs = list(gen) + list(ref)
    y = np.asarray([1] * len(gen) + [0] * len(ref))
    groups = list(groups)
    train_idx, val_idx, test_idx = grouped_split(groups, labels=y, seed=seed,
                                                 test_fraction=test_fraction,
                                                 val_fraction=val_fraction)
    # 只在 grouped-train 负样本上拟合参考 n-gram 模型（无泄漏）。
    train_neg = [seqs[i] for i in train_idx if y[i] == 0]
    ngram_models = {o: CharNGram(o).fit(train_neg) for o in ngram_orders}

    def matrix(fam: str) -> np.ndarray:
        if fam == "ngram_ppl":
            return np.stack([feat_ngram_cross(s, ngram_models) for s in seqs])
        return np.stack([SEQUENCE_FAMILIES[fam](s) for s in seqs])

    results = {}
    for fam in families:
        X = matrix(fam)
        model = HistGradientBoostingClassifier(random_state=seed, max_iter=max_iter,
                                               learning_rate=0.06, max_leaf_nodes=31,
                                               l2_regularization=1.0)
        model.fit(X[train_idx], y[train_idx])
        entry = {"feature_dim": int(X.shape[1])}
        for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
            if not len(idx):
                continue
            scores = model.predict_proba(X[idx])[:, 1]
            metrics = classification_metrics(y[idx], scores)
            lo, hi = bootstrap_auc_ci(y[idx], scores, seed=seed)
            metrics["auc_ci95"] = [lo, hi]
            entry[name] = metrics
        results[fam] = entry
    return {"seed": seed, "test_fraction": test_fraction, "val_fraction": val_fraction,
            "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
            "families": results}


def cumulative_family_forward(gen: Sequence[str], ref: Sequence[str], groups: Sequence,
                              order: Sequence[str], *, seed: int = 42,
                              test_fraction: float = 0.3, val_fraction: float = 0.2,
                              block_len: int = 64, max_iter: int = 100,
                              max_steps: int = 8) -> dict:
    """按给定顺序累积加入特征族；报告边际 test AUC。

    该顺序通常是 family_ablation 报告的单族 test AUC 降序，
    因此这是对贪婪前向选择的一种廉价近似，
    避免了在每一步重新为所有剩余族打分。
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from .detector import bootstrap_auc_ci, classification_metrics, grouped_split

    seqs = list(gen) + list(ref)
    y = np.asarray([1] * len(gen) + [0] * len(ref))
    groups = list(groups)
    train_idx, val_idx, test_idx = grouped_split(groups, labels=y, seed=seed,
                                                 test_fraction=test_fraction,
                                                 val_fraction=val_fraction)
    train_neg = [seqs[i] for i in train_idx if y[i] == 0]
    ngram_models = {o: CharNGram(o).fit(train_neg) for o in (1, 3, 5)}

    def matrix(fam: str) -> np.ndarray:
        if fam == "ngram_ppl":
            return np.stack([feat_ngram_cross(s, ngram_models) for s in seqs])
        return np.stack([SEQUENCE_FAMILIES[fam](s) for s in seqs])

    order = list(order)
    cache = {fam: matrix(fam) for fam in order}
    steps = []
    chosen: List[str] = []
    for fam in order[:max_steps]:
        chosen.append(fam)
        X = np.concatenate([cache[c] for c in chosen], axis=1)
        model = HistGradientBoostingClassifier(random_state=seed, max_iter=max_iter,
                                               learning_rate=0.06, max_leaf_nodes=31,
                                               l2_regularization=1.0)
        model.fit(X[train_idx], y[train_idx])
        scores = model.predict_proba(X[test_idx])[:, 1]
        metrics = classification_metrics(y[test_idx], scores)
        lo, hi = bootstrap_auc_ci(y[test_idx], scores, seed=seed)
        steps.append({"added": fam, "families": list(chosen),
                      "feature_dim": int(X.shape[1]), "test_auc": metrics["auc"],
                      "auc_ci95": [lo, hi]})
    return {"order": order, "steps": steps}


# ---------------------------------------------------------------------------
# 数据集 IO + CLI
# ---------------------------------------------------------------------------
def load_dataset(path: str | Path):
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append({"seq": row["seq"], "label": int(row["label"]),
                         "group": tuple(row["group"])})
    return rows


def run_dataset(path: str | Path, *, drop_prefix: int = 0, block_len: int = 64,
                seed: int = 42, families: Sequence[str] = ALL_FAMILIES,
                skip_classifier: bool = False, skip_greedy: bool = False,
                max_iter: int = 100, max_steps: int = 8, k_max: int = 8) -> dict:
    rows = load_dataset(path)
    gen = [r["seq"][drop_prefix:] for r in rows if r["label"] == 1]
    ref = [r["seq"][drop_prefix:] for r in rows if r["label"] == 0]
    groups = [r["group"] for r in rows if r["label"] == 1] + \
             [r["group"] for r in rows if r["label"] == 0]
    out = {"dataset": str(path), "drop_prefix": int(drop_prefix),
           "block_len": int(block_len), "n_gen": len(gen), "n_ref": len(ref)}
    out["describe"] = describe_families(gen, ref, block_len=block_len, k_max=k_max)
    if not skip_classifier:
        ablation = family_ablation(gen, ref, groups, seed=seed, families=families,
                                   block_len=block_len, max_iter=max_iter)
        out["ablation"] = ablation
        if not skip_greedy:
            fam_auc = ablation["families"]
            order = sorted(fam_auc, key=lambda f: -(
                fam_auc[f].get("test", {}).get("auc") or 0.0))
            out["cumulative_forward"] = cumulative_family_forward(
                gen, ref, groups, order, seed=seed, block_len=block_len,
                max_iter=max_iter, max_steps=max_steps)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="MVP3 feature-family gap diagnostics")
    ap.add_argument("--dataset", action="append", required=True,
                    help="dataset JSONL; may be repeated")
    ap.add_argument("--tag", action="append", default=None,
                    help="tag per dataset (same order as --dataset)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--drop-prefixes", nargs="*", type=int, default=[0],
                    help="prefix lengths to drop before analysis (body views)")
    ap.add_argument("--block-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k-max", type=int, default=8)
    ap.add_argument("--families", nargs="*", default=list(ALL_FAMILIES))
    ap.add_argument("--skip-classifier", action="store_true")
    ap.add_argument("--skip-greedy", action="store_true")
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tags = args.tag or [Path(d).parent.name for d in args.dataset]
    combined = {}
    for ds, tag in zip(args.dataset, tags):
        for dp in args.drop_prefixes:
            key = "%s|drop%d" % (tag, dp)
            print("[diag] %s drop_prefix=%d" % (ds, dp), flush=True)
            combined[key] = run_dataset(ds, drop_prefix=dp, block_len=args.block_len,
                                        seed=args.seed, families=args.families,
                                        skip_classifier=args.skip_classifier,
                                        skip_greedy=args.skip_greedy,
                                        max_iter=args.max_iter,
                                        max_steps=args.max_steps,
                                        k_max=args.k_max)
    (out_dir / "feature_family_gap.json").write_text(json.dumps(combined, indent=2),
                                                     encoding="utf-8")
    print("[done] wrote", out_dir / "feature_family_gap.json")


if __name__ == "__main__":
    main()

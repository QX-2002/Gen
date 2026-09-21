"""MVP5-G 校准器：未校准、边缘和高阶 LM 偏置。

生成分支让冻结的 DNA LM 以某个状态为条件，而不是以逐位置的硬性 cover
profile 为条件。提供三种带版本号的配置：

uncalibrated_lm
    原始 LM 概率，完全不加偏置；
marginal_calibrated_lm
    在 train/validation 序列上拟合的全局 GC、dinucleotide（包括 CpG
    转换）和 order-6 k-mer logit 偏置；
high_order_calibrated_lm
    边缘项加上局部 GC 状态表、局部 GC 动态
    （block 内位置相关的 GC 目标）、CpG 目标 profile、
    run 长度 / homopolymer 偏置以及可选的 detector-feedback 表。

每一项都是加性 logit 偏置，因此存储的参数既可以在 codec 内
逐碱基应用，也可以在向量化的拟合过程中应用。
所有参数都只在 train/validation 序列上拟合；留出的 contig
绝不使用。该 bundle 还携带由相同状态变量构造的
（独立的）软约束。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .baselines import BASES
from .calibration2 import _logit, _softmax_rows, collect_model_probs
from .softconstraint import SoftConstraintConfig, runlength_bias_from_stats

SIGN = np.asarray([-1.0, 1.0, 1.0, -1.0], dtype=np.float64)
BASE_INDEX = {b: i for i, b in enumerate(BASES)}
KINDS = ("uncalibrated_lm", "marginal_calibrated_lm", "high_order_calibrated_lm")


def _local_gc(context: str, window: int, prior: float) -> float:
    seg = context[-window:] if window else context
    gc = seg.count("C") + seg.count("G")
    return (gc + prior * 0.45) / (len(seg) + prior)


def _trailing_run(context: str) -> Tuple[str, int]:
    if not context:
        return "", 0
    base = context[-1]
    n = 0
    for ch in reversed(context):
        if ch != base:
            break
        n += 1
    return base, n


@dataclass
class P5GCalibration:
    """在简单上下文/状态特征上的加性 logit 偏置级联。"""

    kind: str = "uncalibrated_lm"
    global_gc: float = 0.0
    local_gc: Dict[int, float] = field(default_factory=dict)
    dinuc: Dict[str, List[float]] = field(default_factory=dict)
    kmer: Dict[str, List[float]] = field(default_factory=dict)
    feedback: Dict[str, List[float]] = field(default_factory=dict)
    kmer_order: int = 6
    local_window: int = 100
    local_prior: float = 20.0
    n_buckets: int = 10
    components: Tuple[str, ...] = ()
    version: str = "mvp5g_calibration_v1"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def _bucket(self, context: str) -> int:
        frac = _local_gc(context, self.local_window, self.local_prior)
        idx = int(frac * self.n_buckets)
        return min(max(idx, 0), self.n_buckets - 1)

    def adjust(self, values: Sequence[float], context: str = "") -> List[float]:
        """将配置的偏置加到 A/C/G/T logits 上并返回列表。"""
        out = list(float(v) for v in values)
        if self.global_gc:
            for b in range(4):
                out[b] += self.global_gc * SIGN[b]
        if self.local_gc:
            delta = self.local_gc.get(self._bucket(context))
            if delta:
                for b in range(4):
                    out[b] += 0.5 * float(delta) * SIGN[b]
        if self.dinuc and context:
            row = self.dinuc.get(context[-1])
            if row:
                for b in range(4):
                    out[b] += float(row[b])
        if self.kmer and len(context) >= self.kmer_order:
            row = self.kmer.get(context[-self.kmer_order:])
            if row:
                for b in range(4):
                    out[b] += float(row[b])
        if self.feedback:
            key = "b%d|%s|%s" % (self._bucket(context),
                                 context[-1] if context else "-",
                                 context[-self.kmer_order:] if len(context) >= self.kmer_order else "-")
            row = self.feedback.get(key)
            if row:
                for b in range(4):
                    out[b] += float(row[b])
        return out

    __call__ = adjust

    def to_dict(self) -> dict:
        return {
            "version": self.version, "kind": self.kind,
            "components": list(self.components),
            "global_gc": float(self.global_gc),
            "local_gc": {str(k): float(v) for k, v in sorted(self.local_gc.items())},
            "dinuc": {k: [float(x) for x in v] for k, v in sorted(self.dinuc.items())},
            "kmer": {k: [float(x) for x in v] for k, v in sorted(self.kmer.items())},
            "feedback": {k: [float(x) for x in v] for k, v in sorted(self.feedback.items())},
            "kmer_order": int(self.kmer_order),
            "local_window": int(self.local_window),
            "local_prior": float(self.local_prior),
            "n_buckets": int(self.n_buckets),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, blob: dict) -> "P5GCalibration":
        return cls(
            kind=str(blob.get("kind", "uncalibrated_lm")),
            global_gc=float(blob.get("global_gc", 0.0)),
            local_gc={int(k): float(v) for k, v in (blob.get("local_gc") or {}).items()},
            dinuc={k: [float(x) for x in v] for k, v in (blob.get("dinuc") or {}).items()},
            kmer={k: [float(x) for x in v] for k, v in (blob.get("kmer") or {}).items()},
            feedback={k: [float(x) for x in v] for k, v in (blob.get("feedback") or {}).items()},
            kmer_order=int(blob.get("kmer_order", 6)),
            local_window=int(blob.get("local_window", 100)),
            local_prior=float(blob.get("local_prior", 20.0)),
            n_buckets=int(blob.get("n_buckets", 10)),
            components=tuple(blob.get("components", ())),
            version=str(blob.get("version", "mvp5g_calibration_v1")),
            metadata=dict(blob.get("metadata") or {}),
        )

    def content_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    def save(self, path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "P5GCalibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _fit_kmer_table(feats, probs, kmer_order, smooth, min_shrink_count, max_bias):
    n_ctx = 1 << (2 * kmer_order)
    kmer = feats["kmer"]
    target = feats["target"]
    model_sum = np.zeros((n_ctx, 4))
    target_cnt = np.zeros((n_ctx, 4))
    np.add.at(model_sum, kmer, probs)
    np.add.at(target_cnt, kmer, np.eye(4, dtype=np.float64)[target])
    ctx_tot = target_cnt.sum(axis=1)
    table: Dict[str, List[float]] = {}
    for ctx in np.nonzero(ctx_tot)[0]:
        cnt = float(ctx_tot[ctx])
        if cnt < 5:
            continue
        m = (model_sum[ctx] + smooth) / (model_sum[ctx].sum() + smooth * 4)
        t = (target_cnt[ctx] + smooth) / (cnt + smooth * 4)
        delta = np.log(t / m)
        delta *= cnt / (cnt + min_shrink_count)
        delta = np.clip(delta, -max_bias, max_bias)
        key = "".join(BASES[(int(ctx) >> (2 * (kmer_order - 1 - i))) & 3]
                      for i in range(kmer_order))
        table[key] = [float(x) for x in delta]
    return table


def _fit_dinuc_table(feats, probs, smooth, min_shrink_count, max_bias):
    prev = feats["prev"]
    target = feats["target"]
    model_sum = np.zeros((4, 4))
    target_cnt = np.zeros((4, 4))
    for a in range(4):
        mask = prev == a
        if mask.any():
            model_sum[a] = probs[mask].sum(axis=0)
            target_cnt[a] = np.bincount(target[mask], minlength=4)
    table: Dict[str, List[float]] = {}
    for a in range(4):
        cnt = float(target_cnt[a].sum())
        if cnt < 5:
            continue
        m = (model_sum[a] + smooth) / (model_sum[a].sum() + smooth * 4)
        t = (target_cnt[a] + smooth) / (cnt + smooth * 4)
        delta = np.log(t / m)
        delta *= cnt / (cnt + min_shrink_count)
        delta = np.clip(delta, -max_bias, max_bias)
        table[BASES[a]] = [float(x) for x in delta]
    return table


def _fit_global_gc(feats, probs):
    is_gc = (feats["target"] == BASE_INDEX["C"]) | (feats["target"] == BASE_INDEX["G"])
    target_gc = float(is_gc.mean())
    lo_g, hi_g = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo_g + hi_g)
        q = probs * np.exp(mid * SIGN)[None, :]
        q /= q.sum(axis=1, keepdims=True)
        cur = float((q[:, 1] + q[:, 2]).mean())
        if cur < target_gc:
            lo_g = mid
        else:
            hi_g = mid
    return 0.5 * (lo_g + hi_g), target_gc


def _fit_local_gc(feats, probs, n_buckets, min_shrink_count, max_bias):
    bucket = feats["bucket"]
    is_gc = (feats["target"] == BASE_INDEX["C"]) | (feats["target"] == BASE_INDEX["G"])
    gc_prob = probs[:, 1] + probs[:, 2]
    table: Dict[int, float] = {}
    for b in range(n_buckets):
        mask = bucket == b
        cnt = int(mask.sum())
        if cnt < 5:
            continue
        m = float(gc_prob[mask].mean())
        t = float(is_gc[mask].mean())
        delta = _logit(t) - _logit(m)
        delta *= cnt / (cnt + min_shrink_count)
        delta = max(-max_bias, min(max_bias, delta))
        table[b] = float(delta)
    return table


def fit_p5g_calibration(sequence: str, model, *, kind: str = "marginal_calibrated_lm",
                        sample_bases: int = 500_000, window: int = 512,
                        batch_size: int = 32, device: Optional[str] = None,
                        seed: int = 42, local_window: int = 100,
                        local_prior: float = 20.0, n_buckets: int = 10,
                        kmer_order: int = 6, smooth: float = 1.0,
                        min_shrink_count: float = 50.0, max_bias: float = 3.0,
                        stats=None) -> P5GCalibration:
    """在 train/validation 序列上拟合三种校准器之一。"""
    if kind not in KINDS:
        raise ValueError("unknown calibrator kind: " + str(kind))
    if kind == "uncalibrated_lm":
        return P5GCalibration(kind=kind, components=(), metadata={"fitted": False})
    terms = ["gc", "dinuc", "kmer"]
    if kind == "high_order_calibrated_lm":
        terms = ["gc", "local_gc", "dinuc", "kmer"]
    if stats is not None:
        feats, probs = stats
    else:
        feats, probs = collect_model_probs(
            sequence, model, sample_bases=sample_bases, window=window,
            batch_size=batch_size, device=device, seed=seed, local_window=local_window,
            local_prior=local_prior, n_buckets=n_buckets, kmer_order=kmer_order)
    cal = P5GCalibration(kind=kind, kmer_order=kmer_order, local_window=local_window,
                         local_prior=local_prior, n_buckets=n_buckets,
                         components=tuple(terms))
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    if "gc" in terms:
        cal.global_gc, target_gc = _fit_global_gc(feats, probs)
        logp = logp + cal.global_gc * SIGN[None, :]
        probs = _softmax_rows(logp)
        cal.metadata["target_gc"] = target_gc
        cal.metadata["model_gc"] = float((probs[:, 1] + probs[:, 2]).mean())
    if "local_gc" in terms:
        cal.local_gc = _fit_local_gc(feats, probs, n_buckets, min_shrink_count, max_bias)
        if cal.local_gc:
            bias = np.zeros((probs.shape[0], 4))
            for b, d in cal.local_gc.items():
                bias[feats["bucket"] == b] = 0.5 * d * SIGN[None, :]
            logp = logp + bias
            probs = _softmax_rows(logp)
        cal.metadata["local_gc_buckets"] = len(cal.local_gc)
    if "dinuc" in terms:
        cal.dinuc = _fit_dinuc_table(feats, probs, smooth, min_shrink_count, max_bias)
        if cal.dinuc:
            mat = np.zeros((4, 4))
            for a, row in cal.dinuc.items():
                mat[BASE_INDEX[a]] = row
            logp = logp + mat[feats["prev"]]
            probs = _softmax_rows(logp)
    if "kmer" in terms:
        cal.kmer = _fit_kmer_table(feats, probs, kmer_order, smooth,
                                   min_shrink_count, max_bias)
        cal.metadata["kmer_contexts"] = len(cal.kmer)
    cal.metadata.update({
        "sample_bases": int(probs.shape[0]), "window": int(window), "seed": int(seed),
        "smooth": float(smooth), "min_shrink_count": float(min_shrink_count),
        "max_bias": float(max_bias), "fitted": True,
    })
    return cal


# ---------------------------------------------------------------------------
# block 状态约束（run 长度、局部 GC 动态、CpG 动态）
# ---------------------------------------------------------------------------
def fit_gc_target_profile(sequence: str, *, block_len: int, n_bins: int = 16,
                          max_windows: int = 8000, seed: int = 42) -> List[float]:
    """在 block_len 个碱基的 block 内的平均局部 GC 轨迹。"""
    text = "".join(ch for ch in sequence.upper() if ch in BASES)
    if len(text) < block_len + 1:
        return [0.41] * int(n_bins)
    rng = np.random.default_rng(seed)
    n = min(int(max_windows), max(1, len(text) // block_len))
    starts = rng.integers(0, len(text) - block_len, size=n)
    profile = np.zeros(int(n_bins), dtype=np.float64)
    counts = np.zeros(int(n_bins), dtype=np.float64)
    for s in starts:
        chunk = text[int(s):int(s) + block_len]
        gc = np.frombuffer(chunk.encode("ascii"), dtype=np.uint8)
        is_gc = ((gc == ord("C")) | (gc == ord("G"))).astype(np.float64)
        edges = np.linspace(0, block_len, int(n_bins) + 1).astype(int)
        for b in range(int(n_bins)):
            lo, hi = edges[b], max(edges[b] + 1, edges[b + 1])
            profile[b] += float(is_gc[lo:hi].mean())
            counts[b] += 1.0
    return [float(profile[b] / counts[b]) for b in range(int(n_bins))]


def fit_cpg_target_profile(sequence: str, *, block_len: int, n_bins: int = 16,
                           max_windows: int = 4000, seed: int = 42) -> List[float]:
    """block 内局部 CpG 观测/期望轨迹的均值。"""
    text = "".join(ch for ch in sequence.upper() if ch in BASES)
    if len(text) < block_len + 1:
        return [1.0] * int(n_bins)
    rng = np.random.default_rng(seed + 1)
    n = min(int(max_windows), max(1, len(text) // block_len))
    starts = rng.integers(0, len(text) - block_len, size=n)
    profile = np.zeros(int(n_bins), dtype=np.float64)
    counts = np.zeros(int(n_bins), dtype=np.float64)
    edges = np.linspace(0, block_len, int(n_bins) + 1).astype(int)
    for s in starts:
        chunk = text[int(s):int(s) + block_len]
        for b in range(int(n_bins)):
            lo, hi = edges[b], max(edges[b] + 1, edges[b + 1])
            seg = chunk[lo:hi]
            c = seg.count("C")
            g = seg.count("G")
            obs = seg.count("CG")
            expected = (c * g) / max(1, len(seg))
            if expected > 0:
                profile[b] += obs / expected
                counts[b] += 1.0
    out = []
    for b in range(int(n_bins)):
        out.append(float(profile[b] / counts[b]) if counts[b] else 1.0)
    return out


@dataclass
class P5GCalibratorConfig:
    """一个校准及其（独立的）软约束和哈希。"""

    kind: str
    calibration: P5GCalibration
    constraint: SoftConstraintConfig = field(default_factory=SoftConstraintConfig)
    dna_block_len: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    version: str = "mvp5g_calibrator_config_v1"

    def to_dict(self) -> dict:
        return {
            "version": self.version, "kind": self.kind,
            "dna_block_len": int(self.dna_block_len),
            "calibration": self.calibration.to_dict(),
            "constraint": self.constraint.to_dict(),
            "metadata": self.metadata,
            "calibration_hash": self.calibration.content_hash(),
        }

    def content_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    @classmethod
    def from_dict(cls, blob: dict) -> "P5GCalibratorConfig":
        return cls(
            kind=str(blob["kind"]),
            calibration=P5GCalibration.from_dict(blob["calibration"]),
            constraint=SoftConstraintConfig.from_dict(blob.get("constraint") or {}),
            dna_block_len=int(blob.get("dna_block_len", 0)),
            metadata=dict(blob.get("metadata") or {}),
            version=str(blob.get("version", "mvp5g_calibrator_config_v1")),
        )

    def save(self, path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "P5GCalibratorConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_calibrator(kind: str, *, model=None, sequence: Optional[str] = None,
                     dna_block_len: int = 256, device: Optional[str] = None,
                     seed: int = 42, sample_bases: int = 500_000,
                     kmer_order: int = 6, local_window: int = 100,
                     n_buckets: int = 10, profile_bins: int = 16,
                     gc_strength: float = 0.35, cpg_strength: float = 0.10,
                     max_gc_bias: float = 4.0, max_cpg_bias: float = 4.0,
                     stats=None) -> P5GCalibratorConfig:
    """构建三种带版本号校准器配置之一。"""
    if kind not in KINDS:
        raise ValueError("unknown calibrator kind: " + str(kind))
    if kind == "uncalibrated_lm":
        cal = P5GCalibration(kind=kind, components=(), metadata={"fitted": False})
        return P5GCalibratorConfig(kind=kind, calibration=cal, dna_block_len=dna_block_len,
                                   metadata={"fitted": False})
    if sequence is None or model is None:
        raise ValueError("marginal/high-order calibration requires model and sequence")
    if stats is None:
        stats = collect_model_probs(sequence, model, sample_bases=sample_bases,
                                    device=device, seed=seed, kmer_order=kmer_order,
                                    local_window=local_window, n_buckets=n_buckets)
    cal = fit_p5g_calibration(sequence, model, kind=kind, device=device, seed=seed,
                              sample_bases=sample_bases, kmer_order=kmer_order,
                              local_window=local_window, n_buckets=n_buckets, stats=stats)
    constraint = SoftConstraintConfig()
    meta: Dict[str, Any] = {"fitted": True}
    if kind == "high_order_calibrated_lm":
        feats, probs = stats
        constraint.runlength_bias = runlength_bias_from_stats(feats, probs)
        gc_profile = fit_gc_target_profile(sequence, block_len=dna_block_len,
                                           n_bins=profile_bins, seed=seed)
        cpg_profile = fit_cpg_target_profile(sequence, block_len=dna_block_len,
                                             n_bins=profile_bins, seed=seed)
        constraint.gc_target_profile = tuple(gc_profile)
        constraint.gc_strength = float(gc_strength)
        constraint.gc_min_bases = 0
        constraint.max_gc_bias = float(max_gc_bias)
        constraint.target_profile_scale = max(1, int(dna_block_len) // int(profile_bins))
        constraint.gc_window = int(local_window)
        constraint.cpg_target_profile = tuple(cpg_profile)
        constraint.cpg_strength = float(cpg_strength)
        constraint.max_cpg_bias = float(max_cpg_bias)
        meta.update({"runlength_entries": len(constraint.runlength_bias),
                     "gc_profile_bins": len(gc_profile),
                     "cpg_profile_bins": len(cpg_profile)})
    return P5GCalibratorConfig(kind=kind, calibration=cal, constraint=constraint,
                               dna_block_len=dna_block_len, metadata=meta)


def feedback_key(context: str, *, local_window: int = 100, local_prior: float = 20.0,
                 n_buckets: int = 10, kmer_order: int = 6) -> str:
    """detector-feedback 表使用的特征键。"""
    frac = _local_gc(context, local_window, local_prior)
    b = min(max(int(frac * n_buckets), 0), n_buckets - 1)
    prev = context[-1] if context else "-"
    tail = context[-kmer_order:] if len(context) >= kmer_order else "-"
    return "b%d|%s|%s" % (b, prev, tail)


def apply_feedback(calibration: P5GCalibration, table: Dict[str, Sequence[float]]) -> None:
    """将 detector-feedback 表（就地）附加到校准上。"""
    calibration.feedback = {k: [float(x) for x in v] for k, v in table.items()}


__all__ = [
    "KINDS", "SIGN", "P5GCalibration", "P5GCalibratorConfig", "fit_p5g_calibration",
    "fit_gc_target_profile", "fit_cpg_target_profile", "build_calibrator",
    "feedback_key", "apply_feedback",
]

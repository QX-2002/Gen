"""MVP2 软 DNA 约束：数据拟合的同聚物控制，且不会出现死路。

MVP1 codec 使用硬性的 max-homopolymer-4 上限，这比人类 T2T 分布
（chr22 中最长游程为 24）紧得多，且是一个很容易被检测器利用的特征。
MVP2 用一个从验证数据学习到的*软*延续偏置替代它：

    bias[r] = logit P_T2T(extend run of length r) - logit P_model(extend run of length r)

当已输出的前缀已以该碱基结尾时，它会被加到同碱基候选的 logit 上。
软项绝不会把任何候选强制为零，因此同聚物控制不会导致死路。硬性禁用
（motif、显式绝对上限）仍然可用；如果它们禁止了所有候选，确定性的
allow_relax 路径只丢弃硬性项并记录该事件，而不是改变 payload。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .baselines import BASES

ALPHABET = BASES


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    return math.log(p / (1.0 - p))


@dataclass
class SoftConstraintConfig:
    """MVP2 codec 的软/硬约束配置。"""

    hard_max_homopolymer: Optional[int] = None
    runlength_bias: Dict[int, float] = field(default_factory=dict)
    banned_motifs: Tuple[str, ...] = ()
    gc_min: Optional[float] = None
    gc_max: Optional[float] = None
    soft_gc_weight: float = 0.0
    gc_target: Optional[float] = None
    gc_strength: float = 0.0
    gc_min_bases: int = 16
    max_gc_bias: float = 4.0
    gc_target_profile: Tuple[float, ...] = ()
    cpg_target_profile: Tuple[float, ...] = ()
    target_profile_scale: int = 1
    gc_window: int = 0
    cpg_strength: float = 0.0
    max_cpg_bias: float = 4.0
    allow_relax: bool = True
    version: str = "mvp3_soft_constraint_v1"

    def __post_init__(self) -> None:
        if self.hard_max_homopolymer is not None and self.hard_max_homopolymer < 1:
            raise ValueError("hard_max_homopolymer must be >= 1")
        for motif in self.banned_motifs:
            if not motif or any(ch not in ALPHABET for ch in motif):
                raise ValueError("banned motifs must contain only A/C/G/T")
        for key, value in self.runlength_bias.items():
            if int(key) < 1:
                raise ValueError("runlength bias keys are run lengths >= 1")
            if not math.isfinite(float(value)):
                raise ValueError("runlength bias must be finite")
        if self.gc_min is not None and not 0 <= self.gc_min <= 1:
            raise ValueError("gc_min must be in [0,1]")
        if self.gc_max is not None and not 0 <= self.gc_max <= 1:
            raise ValueError("gc_max must be in [0,1]")
        if self.gc_target is not None and not 0 <= self.gc_target <= 1:
            raise ValueError("gc_target must be in [0,1]")
        for value in tuple(self.gc_target_profile) + tuple(self.cpg_target_profile):
            if not math.isfinite(float(value)):
                raise ValueError("target profiles must be finite")
        if self.gc_window < 0:
            raise ValueError("gc_window must be >= 0")
        if self.target_profile_scale < 1:
            raise ValueError("target_profile_scale must be >= 1")

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "hard_max_homopolymer": self.hard_max_homopolymer,
            "runlength_bias": {str(k): float(v) for k, v in sorted(self.runlength_bias.items())},
            "banned_motifs": list(self.banned_motifs),
            "gc_min": self.gc_min,
            "gc_max": self.gc_max,
            "soft_gc_weight": float(self.soft_gc_weight),
            "gc_target": self.gc_target,
            "gc_strength": float(self.gc_strength),
            "gc_min_bases": int(self.gc_min_bases),
            "max_gc_bias": float(self.max_gc_bias),
            "gc_target_profile": [float(x) for x in self.gc_target_profile],
            "cpg_target_profile": [float(x) for x in self.cpg_target_profile],
            "target_profile_scale": int(self.target_profile_scale),
            "gc_window": int(self.gc_window),
            "cpg_strength": float(self.cpg_strength),
            "max_cpg_bias": float(self.max_cpg_bias),
            "allow_relax": bool(self.allow_relax),
        }

    @classmethod
    def from_dict(cls, blob: dict) -> "SoftConstraintConfig":
        return cls(
            hard_max_homopolymer=blob.get("hard_max_homopolymer"),
            runlength_bias={int(k): float(v) for k, v in (blob.get("runlength_bias") or {}).items()},
            banned_motifs=tuple(blob.get("banned_motifs") or ()),
            gc_min=blob.get("gc_min"),
            gc_max=blob.get("gc_max"),
            soft_gc_weight=float(blob.get("soft_gc_weight", 0.0)),
            gc_target=blob.get("gc_target"),
            gc_strength=float(blob.get("gc_strength", 0.0)),
            gc_min_bases=int(blob.get("gc_min_bases", 16)),
            max_gc_bias=float(blob.get("max_gc_bias", 4.0)),
            gc_target_profile=tuple(float(x) for x in (blob.get("gc_target_profile") or ())),
            cpg_target_profile=tuple(float(x) for x in (blob.get("cpg_target_profile") or ())),
            target_profile_scale=int(blob.get("target_profile_scale", 1)),
            gc_window=int(blob.get("gc_window", 0)),
            cpg_strength=float(blob.get("cpg_strength", 0.0)),
            max_cpg_bias=float(blob.get("max_cpg_bias", 4.0)),
            allow_relax=bool(blob.get("allow_relax", True)),
        )


def trailing_run(context: str) -> Tuple[str, int]:
    if not context:
        return "", 0
    base = context[-1]
    n = 0
    for ch in reversed(context):
        if ch != base:
            break
        n += 1
    return base, n


def _gc_fraction(context: str) -> float:
    if not context:
        return 0.5
    gc = context.count("C") + context.count("G")
    return gc / len(context)


def adjust_probabilities(probabilities: Mapping[str, float], context: str = "",
                         config: Optional[SoftConstraintConfig] = None) -> Dict[str, float]:
    """应用软/硬约束并重新归一化；绝不静默丢弃概率质量。"""
    cfg = config or SoftConstraintConfig()
    weights = {b: max(0.0, float(probabilities.get(b, 0.0))) for b in ALPHABET}
    prev, run = trailing_run(context)
    gc_seg = context[-cfg.gc_window:] if cfg.gc_window and len(context) > cfg.gc_window else context
    gc_now = _gc_fraction(gc_seg)

    gc_bias = 0.0
    gc_target_now = None
    if cfg.gc_target_profile:
        scale = max(1, int(cfg.target_profile_scale))
        idx = min(len(context) // scale, len(cfg.gc_target_profile) - 1)
        gc_target_now = float(cfg.gc_target_profile[idx])
    elif cfg.gc_target is not None:
        gc_target_now = float(cfg.gc_target)
    if gc_target_now is not None and cfg.gc_strength and len(context) >= cfg.gc_min_bases:
        err = gc_target_now - gc_now
        gc_bias = max(-cfg.max_gc_bias, min(cfg.max_gc_bias,
                                            cfg.gc_strength * err * (len(context) + 1)))

    cpg_bias = 0.0
    if cfg.cpg_target_profile and cfg.cpg_strength and context:
        scale = max(1, int(cfg.target_profile_scale))
        idx = min(len(context) // scale, len(cfg.cpg_target_profile) - 1)
        target_oe = float(cfg.cpg_target_profile[idx])
        obs = gc_seg.count("CG")
        denom = max(1, len(gc_seg) - 1)
        expected = (gc_seg.count("C") * gc_seg.count("G")) / denom
        oe_now = (obs / expected) if expected > 0 else 0.0
        err = target_oe - oe_now
        cpg_bias = max(-cfg.max_cpg_bias, min(cfg.max_cpg_bias,
                                             cfg.cpg_strength * err * (len(context) + 1)))
    for b in ALPHABET:
        if not weights[b]:
            continue
        candidate = context + b
        if cfg.banned_motifs and any(m in candidate for m in cfg.banned_motifs):
            weights[b] = 0.0
            continue
        new_run = run + 1 if b == prev else 1
        if cfg.hard_max_homopolymer is not None and new_run > cfg.hard_max_homopolymer:
            weights[b] = 0.0
            continue
        bias = gc_bias if b in "CG" else -gc_bias
        if cpg_bias and context:
            if context[-1] == "C" and b == "G":
                bias += cpg_bias
            elif context[-1] == "G" and b == "C":
                bias += cpg_bias
        if cfg.runlength_bias and b == prev and run > 0:
            # 拟合出的表按追加*之前*的游程长度索引。
            bias += float(cfg.runlength_bias.get(run, 0.0))
        if bias:
            weights[b] *= math.exp(bias)

    total = sum(weights.values())
    if total <= 0.0:
        # 确定性放宽：保留软项，仅丢弃导致死路的硬
        # 禁用，然后记录该事件。
        if not cfg.allow_relax:
            raise DeadEndError("no allowed DNA base under hard constraints")
        relaxed = {b: max(float(probabilities.get(b, 0.0)), 1e-12) for b in ALPHABET}
        prev, run = trailing_run(context)
        for b in ALPHABET:
            bias = float(cfg.runlength_bias.get(run, 0.0)) if (cfg.runlength_bias and b == prev and run > 0) else 0.0
            if bias:
                relaxed[b] *= math.exp(bias)
        total = sum(relaxed.values())
        return {b: relaxed[b] / total for b in ALPHABET}
    return {b: weights[b] / total for b in ALPHABET}


class DeadEndError(ValueError):
    """硬约束禁止了所有候选且放宽被禁用。"""


def runlength_bias_from_stats(feats: Mapping[str, np.ndarray], probs: np.ndarray,
                              *, min_shrink_count: float = 100.0,
                              max_bias: float = 4.0, max_run: int = 64) -> Dict[int, float]:
    """从 teacher-forced 特征和模型概率拟合延续偏置。"""
    run = np.asarray(feats["run"], dtype=np.int64)
    prev = np.asarray(feats["prev"], dtype=np.int64)
    target = np.asarray(feats["target"], dtype=np.int64)
    n = probs.shape[0]
    is_continue = target == prev
    model_self = probs[np.arange(n), prev]
    table: Dict[int, float] = {}
    for r in range(1, int(run.max()) + 1):
        mask = run == r
        cnt = int(mask.sum())
        if cnt < 5:
            continue
        t = float(is_continue[mask].mean())
        m = float(model_self[mask].mean())
        delta = _logit(t) - _logit(m)
        delta *= cnt / (cnt + min_shrink_count)
        delta = max(-max_bias, min(max_bias, delta))
        table[r] = delta
    if table:
        keys = sorted(table)
        for r in range(keys[-1] + 1, max_run + 1):
            table[r] = table[keys[-1]]
    return table


def fit_soft_constraint(feats: Mapping[str, np.ndarray], probs: np.ndarray, *,
                        hard_max_homopolymer: Optional[int] = None,
                        banned_motifs: Sequence[str] = (),
                        min_shrink_count: float = 100.0,
                        max_bias: float = 4.0) -> SoftConstraintConfig:
    bias = runlength_bias_from_stats(feats, probs, min_shrink_count=min_shrink_count,
                                     max_bias=max_bias)
    return SoftConstraintConfig(hard_max_homopolymer=hard_max_homopolymer,
                                runlength_bias=bias,
                                banned_motifs=tuple(banned_motifs))


__all__ = ["SoftConstraintConfig", "adjust_probabilities", "trailing_run",
           "runlength_bias_from_stats", "fit_soft_constraint", "DeadEndError"]

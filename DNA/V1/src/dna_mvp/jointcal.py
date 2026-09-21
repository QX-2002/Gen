"""MVP4 第二阶段：联合状态、以 cover 为条件的校准。

MVP3 施加了逐位置的硬性 GC/CpG 目标，产生了过于规整的局部 GC 轨迹，
检测器随后能轻易发现它（MVP3_REPORT.md 2.2）。
MVP4 用以下内容取代硬目标：

  * 从 cover 窗口重采样得到的 *平滑* 目标轨迹；
  * 压缩的 cover 表示（少量 profile 节点 + 插值重建），
    而非完整的逐 bin profile；
  * 一个联合软偏置，把局部 GC、局部 CpG、homopolymer 延续状态
    与 cover 条件化合并到一个条件分布中
    （绝不是逐位置的硬目标）。

这里的一切都生成普通的 SoftConstraintConfig 对象，因此既有的
定点整数 range codec 与离散 DNA 验证路径保持不变。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .baselines import BASES
from .cover import CoverWindow, cpg_target_profile, gc_target_profile
from .softconstraint import SoftConstraintConfig


def smooth_profile(profile: Sequence[float], smooth: int) -> List[float]:
    arr = np.asarray(list(profile), dtype=np.float64)
    if arr.size == 0:
        return []
    if smooth > 1:
        k = np.ones(smooth, dtype=np.float64) / smooth
        arr = np.convolve(arr, k, mode="same")
    return [float(x) for x in arr]


def downsample_profile(profile: Sequence[float], n_knots: int = 8,
                       smooth: int = 1) -> List[float]:
    """压缩的 cover 表示：保留 n_knots 个值，再插值还原。

    这是 MVP4 cover 表示对比中的 “compressed embedding” 方案；
    它丢弃高频振荡，同时保留
    粗粒度的局部轨迹。
    """
    arr = np.asarray(list(profile), dtype=np.float64)
    if arr.size == 0:
        return []
    xs = np.linspace(0.0, 1.0, arr.size)
    xt = np.linspace(0.0, 1.0, int(max(2, n_knots)))
    knots = np.interp(xt, xs, arr)
    if smooth > 1:
        k = np.ones(smooth, dtype=np.float64) / smooth
        knots = np.convolve(knots, k, mode="same")
    rec = np.interp(xs, xt, knots)
    return [float(x) for x in rec]


def resample(profile: Sequence[float], n_positions: int) -> List[float]:
    if not profile:
        return []
    arr = np.asarray(list(profile), dtype=np.float64)
    xs = np.linspace(0.0, 1.0, arr.size)
    xt = np.linspace(0.0, 1.0, int(n_positions))
    return [float(x) for x in np.interp(xt, xs, arr)]


def cover_homopolymer_bias(cover: CoverWindow, base_bias: Dict[int, float],
                           *, max_bias: float = 2.0) -> Dict[int, float]:
    """将拟合的延续 logits 向 cover 的 run 统计量偏移。

    基础表已经在 logit 空间编码了 (T2T host - model)。这里我们
    只加入 cover 相对 host 平均延续的偏差，并做截断。
    """
    out = {int(k): float(v) for k, v in base_bias.items()}
    host = cover.homopolymer or {}
    if not host:
        return out
    for run, p in host.items():
        run = int(run)
        p = min(max(float(p), 1e-6), 1.0 - 1e-6)
        logit = math.log(p / (1.0 - p))
        # host 延续概率 ~0.25 是 4 种碱基下的无信息基线
        shift = max(-max_bias, min(max_bias, logit - math.log(0.25 / 0.75)))
        out[run] = float(out.get(run, 0.0)) + 0.5 * shift
    return out


def build_joint_config(base: SoftConstraintConfig, *,
                       gc_profile: Sequence[float],
                       cpg_profile: Sequence[float],
                       homopolymer_bias: Optional[Dict[int, float]] = None,
                       gc_strength: float = 0.3, cpg_strength: float = 0.1,
                       gc_window: int = 64, max_gc_bias: float = 2.5,
                       max_cpg_bias: float = 1.5, scale: int = 1) -> SoftConstraintConfig:
    """针对一个样本的单个联合 (GC, CpG, homopolymer) 条件约束。"""
    return SoftConstraintConfig(
        hard_max_homopolymer=base.hard_max_homopolymer,
        runlength_bias=dict(homopolymer_bias if homopolymer_bias is not None
                            else base.runlength_bias),
        banned_motifs=tuple(base.banned_motifs),
        gc_min=base.gc_min, gc_max=base.gc_max,
        soft_gc_weight=base.soft_gc_weight,
        gc_target=base.gc_target, gc_strength=gc_strength,
        gc_min_bases=base.gc_min_bases, max_gc_bias=max_gc_bias,
        gc_target_profile=tuple(float(x) for x in gc_profile),
        cpg_target_profile=tuple(float(x) for x in cpg_profile),
        target_profile_scale=int(scale), gc_window=int(gc_window),
        cpg_strength=cpg_strength, max_cpg_bias=max_cpg_bias,
        allow_relax=base.allow_relax,
    )


def cover_representations(cover: CoverWindow, n_positions: int, *,
                          smooth: int = 4, n_knots: int = 8) -> Dict[str, Dict[str, List[float]]]:
    """以 (gc, cpg) profile 的形式返回三种 MVP4 cover 表示。"""
    gc = gc_target_profile(cover, n_positions, smooth=smooth)
    cpg = cpg_target_profile(cover, n_positions, smooth=smooth)
    gc_s = smooth_profile(gc, smooth)
    cpg_s = smooth_profile(cpg, smooth)
    gc_c = downsample_profile(cover.local_gc or [cover.gc] * n_positions, n_knots=n_knots)
    cpg_c = downsample_profile(cover.local_cpg or [cover.cpg_oe] * n_positions, n_knots=n_knots)
    gc_c = smooth_profile(resample(gc_c, n_positions), smooth)
    cpg_c = smooth_profile(resample(cpg_c, n_positions), smooth)
    return {
        "global": {"gc": [float(cover.gc)] * n_positions,
                   "cpg": [float(cover.cpg_oe)] * n_positions},
        "window": {"gc": gc_s, "cpg": cpg_s},
        "compressed": {"gc": gc_c, "cpg": cpg_c},
    }


__all__ = [
    "smooth_profile", "downsample_profile", "resample", "cover_homopolymer_bias",
    "build_joint_config", "cover_representations",
]

"""MVP3 cover 自适应目标：按窗口统计局部 GC/CpG/homopolymer。

MVP2 使用单一全局 GC 目标，但 T2T 的 GC 在 10-30 Mbp
尺度上强烈非平稳，因此没有标量能匹配任意插入位点。cover 窗口
是载荷所要隐藏进其中的参考片段；其位置分辨的统计量
成为生成目标：

    target_GC[t], target_CpG[t], run/homopolymer profile

manifest 只存储派生统计量（绝不存储原始参考序列）并带版本号。拟合使用
train/validation contig；评测使用留出的 contig，"blind" 模式（无 cover）
单独报告。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

CODE_A, CODE_C, CODE_G, CODE_T, CODE_N = 0, 1, 2, 3, 4
GC_CODES = (CODE_C, CODE_G)


def load_contig_codes(store_dir, contig: str) -> np.ndarray:
    path = Path(store_dir) / "contigs" / (contig + ".bin")
    if not path.is_file():
        raise FileNotFoundError(path)
    return np.fromfile(path, dtype=np.uint8)


def _gc_fraction(codes: np.ndarray) -> float:
    if len(codes) == 0:
        return 0.0
    return float(np.isin(codes, GC_CODES).mean())


def _cpg_oe(codes: np.ndarray) -> float:
    if len(codes) < 2:
        return 0.0
    c = int((codes[:-1] == CODE_C).sum())
    g = int((codes[1:] == CODE_G).sum())
    obs = int(((codes[:-1] == CODE_C) & (codes[1:] == CODE_G)).sum())
    n = len(codes)
    exp = (c * g) / max(1, n)
    return float(obs / exp) if exp > 0 else 0.0


def _local_profile(codes: np.ndarray, n_bins: int, metric: str = "gc") -> List[float]:
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    n = len(codes)
    if n == 0:
        return [0.0] * n_bins
    out: List[float] = []
    for b in range(n_bins):
        lo = (b * n) // n_bins
        hi = ((b + 1) * n) // n_bins
        seg = codes[lo:max(hi, lo + 1)]
        if metric == "gc":
            out.append(_gc_fraction(seg))
        elif metric == "cpg":
            out.append(_cpg_oe(seg))
        else:
            raise ValueError("unknown metric " + metric)
    return out


def _homopolymer_profile(codes: np.ndarray, max_run: int = 16) -> Dict[int, float]:
    """来自该窗口的延续概率 P(extend | current run length)。"""
    counts = np.zeros(max_run + 2, dtype=np.float64)
    cont = np.zeros(max_run + 2, dtype=np.float64)
    run = 0
    prev = -1
    for c in codes:
        if c == prev:
            run += 1
        else:
            run = 1
        prev = int(c)
        r = min(run, max_run + 1)
        counts[r] += 1
        if r > 1:
            cont[r] += 1  # 该碱基延续了前一个 run
    table: Dict[int, float] = {}
    for r in range(1, max_run + 1):
        # 对于 run 长度 r，可延续的机会数是 counts[r+1]+cont[r+1]。
        denom = counts[r + 1] if r + 1 <= max_run + 1 else 0.0
        if denom <= 0:
            continue
        table[r] = float(cont[r + 1] / denom)
    return table


@dataclass
class CoverWindow:
    contig: str
    start: int
    length: int
    gc: float
    local_gc: List[float]
    cpg_oe: float
    local_cpg: List[float]
    homopolymer: Dict[int, float] = field(default_factory=dict)
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "contig": self.contig, "start": int(self.start), "length": int(self.length),
            "gc": float(self.gc),
            "local_gc": [float(x) for x in self.local_gc],
            "cpg_oe": float(self.cpg_oe),
            "local_cpg": [float(x) for x in self.local_cpg],
            "homopolymer": {str(k): float(v) for k, v in sorted(self.homopolymer.items())},
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, blob: dict) -> "CoverWindow":
        return cls(
            contig=blob["contig"], start=int(blob["start"]), length=int(blob["length"]),
            gc=float(blob["gc"]),
            local_gc=[float(x) for x in blob.get("local_gc", [])],
            cpg_oe=float(blob.get("cpg_oe", 0.0)),
            local_cpg=[float(x) for x in blob.get("local_cpg", [])],
            homopolymer={int(k): float(v) for k, v in (blob.get("homopolymer") or {}).items()},
            metadata=dict(blob.get("metadata") or {}),
        )


def build_cover_window(codes: np.ndarray, contig: str, start: int, length: int,
                       n_bins: int = 64) -> CoverWindow:
    if start < 0 or length <= 0 or start + length > len(codes):
        raise ValueError("cover window out of range")
    seg = np.asarray(codes[start:start + length], dtype=np.uint8)
    return CoverWindow(
        contig=contig, start=int(start), length=int(length),
        gc=_gc_fraction(seg),
        local_gc=_local_profile(seg, n_bins, "gc"),
        cpg_oe=_cpg_oe(seg),
        local_cpg=_local_profile(seg, n_bins, "cpg"),
        homopolymer=_homopolymer_profile(seg),
        metadata={"n_bins": int(n_bins)},
    )


def gc_target_profile(cover: CoverWindow, n_positions: int, *,
                      smooth: int = 2, lo: float = 0.20, hi: float = 0.62) -> List[float]:
    """将 cover 的局部 GC profile 重采样到 n_positions 个生成碱基。"""
    prof = cover.local_gc
    if not prof:
        return [cover.gc] * n_positions
    arr = np.asarray(prof, dtype=np.float64)
    if smooth > 1:
        k = np.ones(smooth, dtype=np.float64) / smooth
        arr = np.convolve(arr, k, mode="same")
    xs = np.linspace(0.0, 1.0, len(arr))
    xt = np.linspace(0.0, 1.0, n_positions)
    out = np.interp(xt, xs, arr)
    return [float(min(max(v, lo), hi)) for v in out]


def cpg_target_profile(cover: CoverWindow, n_positions: int, *,
                       smooth: int = 2, lo: float = 0.05, hi: float = 1.6) -> List[float]:
    prof = cover.local_cpg
    if not prof:
        return [cover.cpg_oe] * n_positions
    arr = np.asarray(prof, dtype=np.float64)
    if smooth > 1:
        k = np.ones(smooth, dtype=np.float64) / smooth
        arr = np.convolve(arr, k, mode="same")
    xs = np.linspace(0.0, 1.0, len(arr))
    xt = np.linspace(0.0, 1.0, n_positions)
    out = np.interp(xt, xs, arr)
    return [float(min(max(v, lo), hi)) for v in out]


@dataclass
class CoverManifest:
    windows: List[CoverWindow] = field(default_factory=list)
    version: str = "mvp3_cover_manifest_v1"
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"version": self.version, "metadata": self.metadata,
                "windows": [w.to_dict() for w in self.windows]}

    @classmethod
    def from_dict(cls, blob: dict) -> "CoverManifest":
        return cls(windows=[CoverWindow.from_dict(w) for w in blob.get("windows", [])],
                   version=blob.get("version", "mvp3_cover_manifest_v1"),
                   metadata=dict(blob.get("metadata") or {}))

    def save(self, path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "CoverManifest":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def content_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()


def build_manifest(codes: np.ndarray, contig: str, *, n_windows: int, length: int,
                   n_bins: int = 64, seed: int = 0, min_gap: int = 0) -> CoverManifest:
    rng = np.random.default_rng(seed)
    if length <= 0 or length > len(codes):
        raise ValueError("invalid cover length")
    chosen: List[int] = []
    attempts = 0
    while len(chosen) < n_windows and attempts < n_windows * 200:
        attempts += 1
        s = int(rng.integers(0, len(codes) - length))
        if min_gap and any(abs(s - c) < min_gap + length for c in chosen):
            continue
        chosen.append(s)
    windows = [build_cover_window(codes, contig, s, length, n_bins=n_bins) for s in chosen]
    return CoverManifest(windows=windows,
                         metadata={"contig": contig, "length": int(length),
                                   "n_bins": int(n_bins), "seed": int(seed),
                                   "n_windows": len(windows)})




def to_constraint(base, cover: "CoverWindow", *, n_positions: int = 512,
                  gc_strength: float = 0.5, cpg_strength: float = 0.2,
                  max_gc_bias: float = 4.0, max_cpg_bias: float = 3.0,
                  gc_window: int = 64, smooth: int = 2):
    """返回携带此 cover 目标的 SoftConstraintConfig 副本。

    生成位置 t 使用 profile 条目 t（target_profile_scale=1），因此
    n_positions 必须至少等于预期的 DNA 输出长度。
    """
    from .softconstraint import SoftConstraintConfig

    gc_p = gc_target_profile(cover, n_positions, smooth=smooth)
    cpg_p = cpg_target_profile(cover, n_positions, smooth=smooth)
    return SoftConstraintConfig(
        hard_max_homopolymer=base.hard_max_homopolymer,
        runlength_bias=dict(base.runlength_bias),
        banned_motifs=tuple(base.banned_motifs),
        gc_min=base.gc_min, gc_max=base.gc_max,
        soft_gc_weight=base.soft_gc_weight,
        gc_target=base.gc_target, gc_strength=gc_strength,
        gc_min_bases=base.gc_min_bases, max_gc_bias=max_gc_bias,
        gc_target_profile=tuple(gc_p),
        cpg_target_profile=tuple(cpg_p),
        target_profile_scale=1,
        gc_window=gc_window,
        cpg_strength=cpg_strength, max_cpg_bias=max_cpg_bias,
        allow_relax=base.allow_relax,
    )


# 为方便而重新导出
from .softconstraint import SoftConstraintConfig  # noqa: E402


def to_global_constraint(base, cover: "CoverWindow", *, gc_strength: float = 0.4,
                         max_gc_bias: float = 2.0, gc_window: int = 64,
                         cpg_strength: float = 0.0, max_cpg_bias: float = 1.5):
    """只匹配 cover 窗口的整体 GC（不做逐位置振荡）。"""
    from .softconstraint import SoftConstraintConfig

    return SoftConstraintConfig(
        hard_max_homopolymer=base.hard_max_homopolymer,
        runlength_bias=dict(base.runlength_bias),
        banned_motifs=tuple(base.banned_motifs),
        gc_min=base.gc_min, gc_max=base.gc_max, soft_gc_weight=base.soft_gc_weight,
        gc_target=float(cover.gc), gc_strength=gc_strength,
        gc_min_bases=base.gc_min_bases, max_gc_bias=max_gc_bias,
        gc_target_profile=(), cpg_target_profile=(),
        target_profile_scale=1, gc_window=gc_window,
        cpg_strength=cpg_strength, max_cpg_bias=max_cpg_bias,
        allow_relax=base.allow_relax,
    )

__all__ = [
    "CODE_A", "CODE_C", "CODE_G", "CODE_T", "CODE_N", "GC_CODES",
    "load_contig_codes", "CoverWindow", "CoverManifest", "build_cover_window",
    "build_manifest", "gc_target_profile", "cpg_target_profile", "to_constraint",
    "to_global_constraint",
]

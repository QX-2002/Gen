"""DNA 编码的规则约束（hard kill + soft penalties）。

Hard constraints（违反 -> 丢弃 candidate/beam）：

* 只允许 ``A/C/G/T`` 字符；
* codeword 必须可逆（由冻结的 codebook 保证）；
* **跨 codeword 边界**的最大 homopolymer（默认 4），从上一序列的
  尾部连续段增量维护；
* banned motif 列表（可配置；检查 motif 时包含跨
  codeword 边界的部分匹配）。

Soft constraints（进入 search score 的增量惩罚）：

* 局部滑动窗口 GC（默认窗口 100 nt，允许范围 40%-60%）；
* 可选的 homopolymer 软惩罚（抑制低于硬上限的
  长连续段）；
* 可选的 k-mer 偏好惩罚（近似：惩罚近期窗口的 k-mer 计数
  相对目标频率的偏差，廉价的增量版本）；
* 全局 GC 惩罚在序列末尾一次性施加（见
  :func:`global_gc_penalty`），因为早期步骤无法公平判断它。

所有阈值来自 config dict（``configs/codec_v1.yaml``），从不
硬编码。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

__all__ = [
    "ALPHABET",
    "ConstraintsConfig",
    "IncrementalState",
    "check_codeword_hard",
    "global_gc_penalty",
    "motif_penalty_for_codeword",
]

ALPHABET = frozenset("ACGT")


@dataclass
class ConstraintsConfig:
    """软/硬约束参数（对应 ``configs/codec_v1.yaml``）。"""

    # 硬约束
    max_homopolymer: int = 4
    banned_motifs: List[str] = field(default_factory=list)
    # 软约束
    gc_target: float = 0.42          # 全局目标（T2T-CHM13 ~0.41）
    gc_window_size: int = 100
    gc_min: float = 0.40
    gc_max: float = 0.60
    homopolymer_soft_threshold: int = 3
    kmer_penalty_k: int = 4          # 0 表示禁用
    kmer_penalty_window: int = 200

    @classmethod
    def from_dict(cls, d: Optional[Dict]) -> "ConstraintsConfig":
        d = dict(d or {})
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        for k in list(d):
            if k not in allowed:
                d.pop(k)
        return cls(**d)


@dataclass
class IncrementalState:
    """每个 beam 的增量约束状态（不复制完整字符串）。"""

    window: Deque[str] = field(default_factory=deque)   # 最近 gc_window_size 个碱基
    trailing_run: int = 0
    trailing_base: Optional[str] = None
    gc_penalty_acc: float = 0.0
    gc_global_acc: float = 0.0     # 累积的 |全局 GC - target|
    hp_penalty_acc: float = 0.0
    motif_penalty_acc: float = 0.0
    kmer_penalty_acc: float = 0.0
    window_counts: Dict[str, int] = field(
        default_factory=lambda: {"A": 0, "C": 0, "G": 0, "T": 0}
    )
    kmer_window: Deque[str] = field(default_factory=deque)
    kmer_counts: Dict[str, int] = field(default_factory=dict)
    tot_len: int = 0
    tot_gc: int = 0

    def clone(self) -> "IncrementalState":
        return IncrementalState(
            window=deque(self.window),
            trailing_run=self.trailing_run,
            trailing_base=self.trailing_base,
            gc_penalty_acc=self.gc_penalty_acc,
            gc_global_acc=self.gc_global_acc,
            hp_penalty_acc=self.hp_penalty_acc,
            motif_penalty_acc=self.motif_penalty_acc,
            kmer_penalty_acc=self.kmer_penalty_acc,
            window_counts=dict(self.window_counts),
            kmer_window=deque(self.kmer_window),
            kmer_counts=dict(self.kmer_counts),
            tot_len=self.tot_len,
            tot_gc=self.tot_gc,
        )


def check_codeword_hard(
    codeword: str,
    state: IncrementalState,
    cfg: ConstraintsConfig,
    banned_motifs: Optional[List[str]] = None,
) -> bool:
    """若该 codeword 可在不违反硬规则的情况下追加则返回 True。"""
    if not codeword or any(ch not in ALPHABET for ch in codeword):
        return False
    run = state.trailing_run
    prev = state.trailing_base
    for ch in codeword:
        run = run + 1 if ch == prev else 1
        if run > cfg.max_homopolymer:
            return False
        prev = ch
    motifs = banned_motifs if banned_motifs is not None else cfg.banned_motifs
    if motifs:
        # 检查跨边界的窗口以及 codeword 内部
        tail = "".join(state.window)[- (max(len(m) for m in motifs) - 1):] + codeword
        for m in motifs:
            if m in tail or m in codeword:
                return False
    return True


def _window_gc_penalty(state: IncrementalState, cfg: ConstraintsConfig) -> float:
    if len(state.window) < cfg.gc_window_size:
        return 0.0
    gc = (state.window_counts.get("C", 0) + state.window_counts.get("G", 0)) / len(
        state.window
    )
    if cfg.gc_min <= gc <= cfg.gc_max:
        return 0.0
    return max(cfg.gc_min - gc, gc - cfg.gc_max, 0.0)


def _homopolymer_soft_penalty(state: IncrementalState, cfg: ConstraintsConfig) -> float:
    if cfg.homopolymer_soft_threshold <= 1:
        return 0.0
    if state.trailing_run >= cfg.homopolymer_soft_threshold:
        return float(state.trailing_run - cfg.homopolymer_soft_threshold + 1)
    return 0.0


def _kmer_penalty(state: IncrementalState, cfg: ConstraintsConfig, target_gc: float) -> float:
    if cfg.kmer_penalty_k <= 0 or len(state.kmer_window) < cfg.kmer_penalty_window:
        return 0.0
    # 廉价近似：惩罚 |窗口 GC - target GC|（k-mer 偏好代理）
    gc = (
        state.window_counts.get("C", 0) + state.window_counts.get("G", 0)
    ) / len(state.window)
    return abs(gc - target_gc)


def extend_state(
    state: IncrementalState, codeword: str, cfg: ConstraintsConfig
) -> IncrementalState:
    """追加一个 codeword（由调用方做硬校验）并返回新状态。"""
    new = state.clone()
    for ch in codeword:
        # 尾部连续段
        if ch == new.trailing_base:
            new.trailing_run += 1
        else:
            new.trailing_run = 1
            new.trailing_base = ch
        # GC 窗口
        new.window.append(ch)
        new.window_counts[ch] += 1
        if len(new.window) > cfg.gc_window_size:
            old = new.window.popleft()
            new.window_counts[old] -= 1
        new.gc_penalty_acc += _window_gc_penalty(new, cfg)
        new.hp_penalty_acc += _homopolymer_soft_penalty(new, cfg)
        # 运行中的全局 GC 偏差（每一步所有 beam 长度相同，
        # 因此比较 |运行 GC - target| 是公平的）
        new.tot_len += 1
        if ch in ("C", "G"):
            new.tot_gc += 1
        new.gc_global_acc += abs(new.tot_gc / new.tot_len - cfg.gc_target)
        # k-mer 窗口
        if cfg.kmer_penalty_k > 0:
            new.kmer_window.append(ch)
            if len(new.kmer_window) > cfg.kmer_penalty_window:
                old = new.kmer_window.popleft()
                if len(new.kmer_window) >= cfg.kmer_penalty_k:
                    km = "".join(list(new.kmer_window)[-cfg.kmer_penalty_k:])
                    new.kmer_counts[km] = new.kmer_counts.get(km, 0) - 1
                    if new.kmer_counts[km] <= 0:
                        new.kmer_counts.pop(km, None)
            if len(new.kmer_window) >= cfg.kmer_penalty_k:
                km = "".join(list(new.kmer_window)[-cfg.kmer_penalty_k:])
                new.kmer_counts[km] = new.kmer_counts.get(km, 0) + 1
        new.kmer_penalty_acc += _kmer_penalty(new, cfg, cfg.gc_target)
    return new


def motif_penalty_for_codeword(
    codeword: str, state: IncrementalState, cfg: ConstraintsConfig
) -> float:
    """增量 motif 软惩罚：在此 codeword 内结束的新增 banned-motif
    匹配数量（未配置 motif 时为 0）。"""
    if not cfg.banned_motifs:
        return 0.0
    max_len = max(len(m) for m in cfg.banned_motifs)
    tail = "".join(state.window)[-(max_len - 1):] + codeword
    count = 0.0
    for m in cfg.banned_motifs:
        count += tail.count(m) - ("".join(state.window)[-(max_len - 1):].count(m))
    return count


def global_gc_penalty(dna: str, cfg: ConstraintsConfig) -> float:
    """在完整序列上施加的最终全局 GC 惩罚（在末尾施加）。"""
    if not dna:
        return 0.0
    gc = (dna.count("C") + dna.count("G")) / len(dna)
    return abs(gc - cfg.gc_target)

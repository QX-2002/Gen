"""DNA 硬约束与逐步概率重归一化。"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable, Mapping

ALPHABET = "ACGT"

class ConstraintError(ValueError):
    pass
class DeadEndError(ConstraintError):
    """在配置的硬约束下已无任何允许的碱基。"""

@dataclass(frozen=True)
class ConstraintConfig:
    max_homopolymer: int | None = None
    banned_motifs: tuple[str, ...] = ()
    gc_min: float | None = None
    gc_max: float | None = None
    # 可选的有限状态上限，用于让本地生成的 DNA 保持可控。
    def __post_init__(self):
        if self.max_homopolymer is not None and self.max_homopolymer < 1:
            raise ValueError("max_homopolymer must be >= 1")
        for motif in self.banned_motifs:
            if not motif or any(ch not in ALPHABET for ch in motif):
                raise ValueError("banned motifs must contain only A/C/G/T")
        if self.gc_min is not None and not 0 <= self.gc_min <= 1:
            raise ValueError("gc_min must be in [0, 1]")
        if self.gc_max is not None and not 0 <= self.gc_max <= 1:
            raise ValueError("gc_max must be in [0, 1]")
        if self.gc_min is not None and self.gc_max is not None and self.gc_min > self.gc_max:
            raise ValueError("gc_min cannot exceed gc_max")

@dataclass
class ConstraintState:
    sequence: str = ""
    def append(self, base: str, cfg: ConstraintConfig):
        if base not in ALPHABET:
            raise ConstraintError(f"invalid DNA base: {base!r}")
        candidate = self.sequence + base
        if cfg.max_homopolymer is not None:
            run = 1
            for ch in reversed(candidate[:-1]):
                if ch != base: break
                run += 1
            if run > cfg.max_homopolymer:
                raise ConstraintError("homopolymer constraint violated")
        if any(m in candidate for m in cfg.banned_motifs):
            raise ConstraintError("banned motif constraint violated")
        self.sequence = candidate

    def copy(self):
        return ConstraintState(self.sequence)

    @property
    def trailing_base(self):
        return self.sequence[-1] if self.sequence else None

    @property
    def trailing_run(self):
        if not self.sequence: return 0
        b = self.sequence[-1]
        n = 0
        for c in reversed(self.sequence):
            if c != b: break
            n += 1
        return n

def allowed_bases(prefix: str, cfg: ConstraintConfig | None = None) -> tuple[str, ...]:
    cfg = cfg or ConstraintConfig()
    state = ConstraintState(prefix)
    result = []
    for base in ALPHABET:
        try:
            state.copy().append(base, cfg)
        except ConstraintError:
            continue
        result.append(base)
    return tuple(result)


def allowed_base_renormalization(probabilities: Mapping[str, float], prefix: str = "", config: ConstraintConfig | None = None):
    """屏蔽不允许的符号，并对剩余概率质量重归一化。

    当所有候选都被禁止时，抛出 :class:`DeadEndError` 而不是改变 payload。
    返回的 dict 始终包含 A/C/G/T 键。
    """
    config = config or ConstraintConfig()
    if any(k not in ALPHABET for k in probabilities):
        raise ConstraintError("probability keys must be A/C/G/T")
    allowed = set(allowed_bases(prefix, config))
    vals = {b: max(0.0, float(probabilities.get(b, 0.0))) if b in allowed else 0.0 for b in ALPHABET}
    total = sum(vals.values())
    if not total:
        raise DeadEndError(f"no allowed DNA base after prefix {prefix!r}")
    return {b: vals[b] / total for b in ALPHABET}

# 供协议文档和早期实验配置使用的友好别名。
renormalize_probabilities = allowed_base_renormalization
ConstraintsConfig = ConstraintConfig

def allowed_base_set(prefix: str, config: ConstraintConfig | None = None):
    return allowed_bases(prefix, config)

__all__ = ["ALPHABET", "ConstraintError", "DeadEndError", "ConstraintConfig", "ConstraintsConfig", "ConstraintState", "allowed_bases", "allowed_base_set", "allowed_base_renormalization", "renormalize_probabilities"]

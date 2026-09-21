"""MVP5-G 第三阶段：detector-in-the-loop 的生成器更新。

在高阶校准器之上比较三种更新策略：

1. blackbox_validation_calibration —— 对 detector-feedback 强度做网格
   搜索，每个候选都用 *真实离散* 的 P5G codec 重新生成，
   再由一个新的 validation detector 打分；
2. ranking_policy_gradient —— 基于排名的搜索，每轮后在最佳生成
   batch 上重新拟合 feedback 方向；
3. soft_sequence_surrogate —— 在由 teacher-forced LM logits 构建的
   可微软序列 surrogate 上优化强度，然后用真实
   codec 确认。

feedback 项是在 (local-GC bucket, previous base, order-k context)
状态上的加性 logit 偏置。方向以判别方式在 *当前* 生成序列
与留出的真实 DNA 之间拟合，因此它针对的是检测器仍然看到的
残余。证据始终来自真实 codec 和独立的 detector seed；
软损失绝不作为最终结果报告。
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .baselines import BASES
from .calibration2 import _logit
from .mvp5g_calibrator import P5GCalibration, P5GCalibratorConfig, feedback_key

BASE_INDEX = {b: i for i, b in enumerate(BASES)}
SIGN = np.asarray([-1.0, 1.0, 1.0, -1.0], dtype=np.float64)


def state_key(context: str, *, local_window: int = 100, local_prior: float = 20.0,
              n_buckets: int = 10, kmer_order: int = 6) -> str:
    return feedback_key(context, local_window=local_window, local_prior=local_prior,
                        n_buckets=n_buckets, kmer_order=kmer_order)


def _context_at(seq: str, i: int, local_window: int, kmer_order: int) -> str:
    lo = max(0, i - local_window)
    return seq[lo:i]


def fit_feedback_direction(generated: Sequence[str], real: Sequence[str], *,
                           local_window: int = 100, local_prior: float = 20.0,
                           n_buckets: int = 10, kmer_order: int = 6,
                           smooth: float = 1.0, min_count: int = 4,
                           max_entries: int = 20000, clip: float = 3.0
                           ) -> Dict[str, List[float]]:
    """在 (bucket, prev, kmer) 状态上的判别方向。

    正项标记检测器与真实 DNA 相关联的 (state, base) 对。
    因此把 alpha * direction 加到 LM logits 上，会在这些状态上
    把生成分布推向真实分布。
    """
    def count(seqs):
        table: Dict[str, List[float]] = {}
        for seq in seqs:
            for i in range(1, len(seq)):
                key = state_key(_context_at(seq, i, local_window, kmer_order),
                                local_window=local_window, local_prior=local_prior,
                                n_buckets=n_buckets, kmer_order=kmer_order)
                row = table.get(key)
                if row is None:
                    row = [0.0, 0.0, 0.0, 0.0]
                    table[key] = row
                row[BASE_INDEX[seq[i]]] += 1.0
        return table

    rc = count(real)
    gc = count(generated)
    keys = set(rc) | set(gc)
    scored: List[Tuple[float, str, List[float]]] = []
    for key in keys:
        r = rc.get(key, [0.0] * 4)
        g = gc.get(key, [0.0] * 4)
        nr, ng = sum(r), sum(g)
        if nr + ng < min_count:
            continue
        rp = (np.asarray(r) + smooth) / (nr + smooth * 4)
        gp = (np.asarray(g) + smooth) / (ng + smooth * 4)
        delta = np.log(rp / gp)
        delta = delta - delta.mean()
        delta = np.clip(delta, -clip, clip)
        scored.append((float(nr + ng), key, [float(x) for x in delta]))
    scored.sort(key=lambda x: -x[0])
    scored = scored[: int(max_entries)]
    return {key: vec for _w, key, vec in scored}


def apply_direction(bundle: P5GCalibratorConfig, direction: Dict[str, Sequence[float]],
                    alpha: float) -> P5GCalibratorConfig:
    """返回一个 bundle，其校准携带 feedback = alpha * direction。"""
    cal = P5GCalibration.from_dict(bundle.calibration.to_dict())
    cal.feedback = {k: [float(alpha) * float(v) for v in vec]
                    for k, vec in direction.items()}
    return replace(bundle, calibration=cal)


# ---------------------------------------------------------------------------
# 软 surrogate
# ---------------------------------------------------------------------------
def teacher_forced_logits(lm, sequences: Sequence[str], device: str = "cpu"):
    """每条序列一次 forward；返回 (logits4 (N,L,4), tokens (N,L), lengths)。"""
    import torch
    from .dna_lm import BASE_TO_ID, BOS
    base_cols = [BASE_TO_ID[b] for b in BASES]
    L = max(len(s) for s in sequences)
    N = len(sequences)
    logits_out = np.zeros((N, L, 4), dtype=np.float32)
    tokens_out = np.full((N, L), -1, dtype=np.int64)
    lengths = np.zeros(N, dtype=np.int64)
    with torch.no_grad():
        for n, seq in enumerate(sequences):
            base_ids = [BASE_TO_ID[c] for c in seq]
            inp = torch.tensor([[BOS] + base_ids], dtype=torch.long, device=device)
            logits = lm(inp)[0, :, base_cols].float().cpu().numpy()
            k = len(seq)
            logits_out[n, :k] = logits[:k]
            # 存储 0..3 的碱基索引，使 token id 4..7 永远不会泄漏进
            # BASE 索引或 CE 目标比较。
            tokens_out[n, :k] = [BASE_INDEX[c] for c in seq]
            lengths[n] = k
    return logits_out, tokens_out, lengths


def soft_surrogate_objective(logits4, tokens, keys, alpha, *, lam: float = 0.05):
    """针对标量 feedback 强度的可微 score + CE 惩罚。"""
    keys_arr = np.asarray(keys, dtype=np.float64)  # 每个位置的 (L,4) 方向
    z = logits4.astype(np.float64) + float(alpha) * keys_arr
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p = p / p.sum(axis=-1, keepdims=True)
    # 最大化期望的真实 vs 生成 log 比值方向，会把
    # 软分布推向真实 DNA，因此目标函数取其相反数。
    score = -float((p * keys_arr).sum()) + 0.5 * float(alpha) ** 2 * 0.01
    ce = 0.0
    for b in range(4):
        mask = tokens == b
        if mask.any():
            ce -= float(np.log(np.clip(p[mask, b], 1e-12, None)).sum())
    n = max(1, int((tokens >= 0).sum()))
    return score + float(lam) * ce / n


def direction_per_position(logits4, tokens, lengths, direction, *, local_window=100,
                           local_prior=20.0, n_buckets=10, kmer_order=6):
    """(N,L,4) 的方向向量张量，与每个目标位置对齐。"""
    N, L, _ = logits4.shape
    out = np.zeros((N, L, 4), dtype=np.float64)
    # 需要原始序列来重建上下文；从 tokens 还原碱基。
    for n in range(N):
        k = int(lengths[n])
        seq = "".join(BASES[int(t)] for t in tokens[n, :k])
        for i in range(k):
            key = state_key(_context_at(seq, i, local_window, kmer_order),
                            local_window=local_window, local_prior=local_prior,
                            n_buckets=n_buckets, kmer_order=kmer_order)
            vec = direction.get(key)
            if vec is not None:
                out[n, i] = vec
    return out


def optimize_soft_surrogate(logits4, tokens, lengths, direction, *, grid=None,
                            lam: float = 0.05, **kwargs):
    """在软 surrogate 上对 alpha 做线搜索；返回 (alpha, history)。"""
    if grid is None:
        grid = [-0.2, -0.1, 0.0, 0.1, 0.2, 0.4]
    pos_dir = direction_per_position(logits4, tokens, lengths, direction, **kwargs)
    history = []
    best = (0.0, float("inf"))
    for alpha in grid:
        value = 0.0
        for n in range(logits4.shape[0]):
            k = int(lengths[n])
            if k == 0:
                continue
            value += soft_surrogate_objective(logits4[n, :k], tokens[n, :k],
                                              pos_dir[n, :k], alpha, lam=lam)
        history.append({"alpha": float(alpha), "objective": float(value)})
        if value < best[1]:
            best = (float(alpha), float(value))
    return best[0], history


__all__ = [
    "state_key", "fit_feedback_direction", "apply_direction",
    "teacher_forced_logits", "soft_surrogate_objective", "direction_per_position",
    "optimize_soft_surrogate",
]

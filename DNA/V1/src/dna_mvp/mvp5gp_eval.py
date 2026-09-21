"""MVP5-G-P 评估辅助函数：causal LM 指标、zero-shot NLL、自然度。

这些函数消费原生 DNA_LM 与 mvp5gp_models.HFDNAAdapter 共同暴露的
9 符号 logits 契约：model(inputs) -> (B, L, >=8)，其中 A/C/G/T logits
位于第 4..7 列。绝不读取 sidecar。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .dna_lm import BASE_TO_ID
from .metrics import naturalness_report2, window_gc

BASES = "ACGT"


def base_logits4(model, inputs: torch.Tensor) -> torch.Tensor:
    out = model(inputs)
    logits = out.logits if hasattr(out, "logits") else out
    if logits.ndim != 3:
        raise ValueError("expected (batch, length, vocab) logits, got " + str(tuple(logits.shape)))
    return logits[..., 4:8].float()


@torch.no_grad()
def lm_eval(model, sequence: str, *, window: int = 256, n_windows: int = 128,
            batch_size: int = 8, device: str = "cuda:0", seed: int = 0) -> Dict[str, object]:
    """在语料切片上的 teacher-forced CE / bits-per-base / 困惑度 / accuracy。"""
    text = "".join(ch for ch in sequence.upper() if ch in BASES)
    if len(text) < window + 2:
        raise ValueError("sequence too short for lm_eval")
    rng = np.random.default_rng(seed)
    n_windows = int(min(n_windows, max(1, (len(text) - window - 1) // max(1, window // 2))))
    max_start = len(text) - window - 1
    starts = rng.integers(0, max_start + 1, size=n_windows)
    total_nll = 0.0
    total_tok = 0
    correct = 0
    chunks: List[np.ndarray] = []
    for i in range(0, len(starts), batch_size):
        segs = [text[int(s):int(s) + window + 1] for s in starts[i:i + batch_size]]
        inputs = torch.tensor([[BASE_TO_ID[c] for c in seg[:-1]] for seg in segs], device=device)
        targets = torch.tensor([[BASE_TO_ID[c] - 4 for c in seg[1:]] for seg in segs],
                               device=device)
        logits = base_logits4(model, inputs)
        logp = torch.log_softmax(logits, dim=-1)
        nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        total_nll += float(nll.sum().item())
        total_tok += int(nll.numel())
        correct += int((logits.argmax(-1) == targets).sum().item())
        chunks.append(nll.reshape(-1).cpu().numpy())
    nll_all = np.concatenate(chunks)
    ce_nat = total_nll / total_tok
    return {
        "window": int(window),
        "n_windows": int(n_windows),
        "n_positions": int(total_tok),
        "ce_nat": float(ce_nat),
        "bits_per_base": float(ce_nat / math.log(2.0)),
        "perplexity": float(math.exp(ce_nat)),
        "accuracy": float(correct / total_tok),
        "nll_std": float(nll_all.std()),
    }


@torch.no_grad()
def sequence_nll(model, seqs: Sequence[str], *, window: int = 512, batch_size: int = 8,
                 device: str = "cuda:0", max_windows: int = 0) -> List[float]:
    """以非重叠窗口打分，得到每条序列的平均逐碱基 NLL。

    不同长度的窗口分别组成 batch，使张量各行保持
    矩形（一条序列的最后一个窗口通常更短）。
    """
    pieces: List[List[str]] = []
    for s in seqs:
        s = "".join(ch for ch in s.upper() if ch in BASES)
        wins = [s[j:j + window] for j in range(0, len(s), window)]
        if max_windows:
            wins = wins[:int(max_windows)]
        pieces.append(wins or [""])
    nll_sum = [0.0] * len(seqs)
    nll_cnt = [0] * len(seqs)
    buckets: Dict[int, List] = {}
    for i, ps in enumerate(pieces):
        for p in ps:
            if len(p) >= 2:
                buckets.setdefault(len(p), []).append((i, p))
    for length, items in buckets.items():
        for j in range(0, len(items), batch_size):
            batch = items[j:j + batch_size]
            segs = [p for _i, p in batch]
            inputs = torch.tensor([[BASE_TO_ID[c] for c in seg[:-1]] for seg in segs],
                                  device=device)
            targets = torch.tensor([[BASE_TO_ID[c] - 4 for c in seg[1:]] for seg in segs],
                                   device=device)
            logits = base_logits4(model, inputs)
            logp = torch.log_softmax(logits, dim=-1)
            nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            rows = nll.sum(dim=1).cpu().tolist()
            for (idx, _p), val in zip(batch, rows):
                nll_sum[idx] += float(val)
                nll_cnt[idx] += int(nll.shape[1])
    return [(nll_sum[i] / nll_cnt[i]) if nll_cnt[i] else float("nan")
            for i in range(len(seqs))]


def roc_auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray([1] * len(pos) + [0] * len(neg))
    s = np.asarray(list(pos) + list(neg), dtype=np.float64)
    if len(set(y.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def bootstrap_auc_ci(pos: Sequence[float], neg: Sequence[float], *, n_boot: int = 1000,
                     seed: int = 42, alpha: float = 0.05) -> Tuple[float, float]:
    from sklearn.metrics import roc_auc_score
    y = np.asarray([1] * len(pos) + [0] * len(neg))
    s = np.asarray(list(pos) + list(neg), dtype=np.float64)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx].tolist())) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], s[idx]))
    if not aucs:
        return (float("nan"), float("nan"))
    return tuple(float(x) for x in np.quantile(aucs, [alpha / 2, 1 - alpha / 2]))


def zero_shot_detector(model, pos: Sequence[str], neg: Sequence[str], *, window: int = 512,
                       batch_size: int = 8, device: str = "cuda:0", seed: int = 42,
                       max_windows: int = 0) -> Dict[str, object]:
    """以逐序列平均 NLL 作为 zero-shot 真实 vs 生成分数。"""
    ps = sequence_nll(model, list(pos), window=window, batch_size=batch_size, device=device,
                      max_windows=max_windows)
    ns = sequence_nll(model, list(neg), window=window, batch_size=batch_size, device=device,
                      max_windows=max_windows)
    auc = roc_auc(ps, ns)
    ci = bootstrap_auc_ci(ps, ns, seed=seed)
    return {"window": int(window), "n_pos": len(ps), "n_neg": len(ns),
            "pos_nll_mean": float(np.mean(ps)), "neg_nll_mean": float(np.mean(ns)),
            "auc": auc, "auc_ci95": [float(ci[0]), float(ci[1])]}


def naturalness_panel(seqs: Sequence[str], reference: str, *, max_bases: int = 1_000_000,
                      k_values: Sequence[int] = (1, 2, 3, 4, 6, 8)) -> Dict[str, object]:
    generated = "".join(seqs)
    ref = reference[: max(len(generated), 200000)]
    rep = naturalness_report2(generated, ref, k_values=tuple(k_values),
                              local_windows=(100, 500, 1000), cpg_window=500,
                              max_homopolymer=48)
    rep["n_sequences"] = len(seqs)
    rep["generated_bases"] = len(generated)
    for w in (100, 500, 1000):
        rep["local_gc_std_%d" % w] = float(np.std(window_gc(generated, w, stride=max(1, w // 2))))
    return rep


__all__ = [
    "base_logits4", "lm_eval", "sequence_nll", "roc_auc", "bootstrap_auc_ci",
    "zero_shot_detector", "naturalness_panel",
]

"""仅用于验证的 MVP2 复合 logit 校准，针对 DNA LM。

MVP2 codec 保留确定性的定点整数 range coder，但把单一的二核苷酸偏置
替换为一小组*学习得到的*对数比值偏置，这些偏置仅在训练/验证序列上
拟合：

    全局 GC  ->  局部 GC（加窗）  ->  二核苷酸  ->  order-k k-mer

每个分量都在 logit 空间加入可加偏置，因此级联的应用满足结合律，
同一组存储参数既可在向量化拟合过程中求值（跨多个 teacher-forced
窗口），也可在 codec 内逐碱基求值。留出的测试染色体绝不影响
拟合。

传入 components= 可禁用某个分量以做消融。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .baselines import BASES
from .dna_lm import BASE_TO_ID

# A C G T -> C/G 为 +1，A/T 为 -1
SIGN = np.asarray([-1.0, 1.0, 1.0, -1.0], dtype=np.float64)
BASE_INDEX = {b: i for i, b in enumerate(BASES)}
ALL_COMPONENTS = ("gc", "local_gc", "dinuc", "kmer")


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    return math.log(p / (1.0 - p))


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def _local_gc(context: str, window: int, prior: float) -> float:
    seg = context[-window:]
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
class CompositeCalibration:
    """按简单上下文特征索引的可加 logit 偏置级联。"""

    global_gc: float = 0.0
    local_gc: Dict[int, float] = field(default_factory=dict)
    dinuc: Dict[str, List[float]] = field(default_factory=dict)
    kmer: Dict[str, List[float]] = field(default_factory=dict)
    kmer_order: int = 6
    local_window: int = 100
    local_prior: float = 20.0
    n_buckets: int = 10
    components: Tuple[str, ...] = ALL_COMPONENTS
    metadata: Dict[str, Any] = field(default_factory=dict)

    def _bucket(self, context: str) -> int:
        frac = _local_gc(context, self.local_window, self.local_prior)
        idx = int(frac * self.n_buckets)
        return min(max(idx, 0), self.n_buckets - 1)

    def adjust(self, values: Sequence[float], context: str = "") -> List[float]:
        """将配置的偏置加到 A/C/G/T logits 上并返回列表。"""
        out = list(float(v) for v in values)
        if "gc" in self.components and self.global_gc:
            for b in range(4):
                out[b] += self.global_gc * SIGN[b]
        if "local_gc" in self.components and self.local_gc:
            delta = self.local_gc.get(self._bucket(context))
            if delta:
                for b in range(4):
                    out[b] += 0.5 * float(delta) * SIGN[b]
        if "dinuc" in self.components and context and self.dinuc:
            row = self.dinuc.get(context[-1])
            if row:
                for b in range(4):
                    out[b] += float(row[b])
        if "kmer" in self.components and self.kmer and len(context) >= self.kmer_order:
            row = self.kmer.get(context[-self.kmer_order:])
            if row:
                for b in range(4):
                    out[b] += float(row[b])
        return out

    def to_dict(self) -> dict:
        return {
            "version": "mvp2_composite_calibration_v1",
            "components": list(self.components),
            "global_gc": float(self.global_gc),
            "local_gc": {str(k): float(v) for k, v in sorted(self.local_gc.items())},
            "dinuc": {k: [float(x) for x in v] for k, v in sorted(self.dinuc.items())},
            "kmer": {k: [float(x) for x in v] for k, v in sorted(self.kmer.items())},
            "kmer_order": int(self.kmer_order),
            "local_window": int(self.local_window),
            "local_prior": float(self.local_prior),
            "n_buckets": int(self.n_buckets),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, blob: dict) -> "CompositeCalibration":
        return cls(
            global_gc=float(blob.get("global_gc", 0.0)),
            local_gc={int(k): float(v) for k, v in (blob.get("local_gc") or {}).items()},
            dinuc={k: [float(x) for x in v] for k, v in (blob.get("dinuc") or {}).items()},
            kmer={k: [float(x) for x in v] for k, v in (blob.get("kmer") or {}).items()},
            kmer_order=int(blob.get("kmer_order", 6)),
            local_window=int(blob.get("local_window", 100)),
            local_prior=float(blob.get("local_prior", 20.0)),
            n_buckets=int(blob.get("n_buckets", 10)),
            components=tuple(blob.get("components", ALL_COMPONENTS)),
            metadata=dict(blob.get("metadata") or {}),
        )

    def metadata_dict(self) -> dict:
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return {"kind": "mvp2_composite",
                "hash": hashlib.sha256(payload.encode()).hexdigest(),
                "components": list(self.components), **self.metadata}

    def save(self, path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "CompositeCalibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _window_features(text: str, *, local_window: int, local_prior: float, n_buckets: int,
                     kmer_order: int) -> Dict[str, np.ndarray]:
    """位置 t 的特征，上下文为 text[:t+1]，目标为 text[t+1]。"""
    T = len(text) - 1
    prev = np.empty(T, dtype=np.int64)
    run = np.empty(T, dtype=np.int64)
    bucket = np.empty(T, dtype=np.int64)
    kmer = np.empty(T, dtype=np.int64)
    target = np.empty(T, dtype=np.int64)
    run_len = 0
    gc_count = 0
    for t in range(T):
        ch = text[t]
        if t == 0:
            run_len = 1
        elif ch == text[t - 1]:
            run_len += 1
        else:
            run_len = 1
        if ch in "CG":
            gc_count += 1
        if t - local_window >= 0 and text[t - local_window] in "CG":
            gc_count -= 1
        n = t - max(0, t - local_window + 1) + 1
        frac = (gc_count + local_prior * 0.45) / (n + local_prior)
        prev[t] = BASE_INDEX[ch]
        run[t] = run_len
        bucket[t] = min(max(int(frac * n_buckets), 0), n_buckets - 1)
        key = text[max(0, t - kmer_order + 1):t + 1]
        val = 0
        for c in key:
            val = (val << 2) | BASE_INDEX[c]
        kmer[t] = val
        target[t] = BASE_INDEX[text[t + 1]]
    return {"prev": prev, "run": run, "bucket": bucket, "kmer": kmer, "target": target}


@torch.no_grad()
def collect_model_probs(sequence: str, model, *, sample_bases: int = 500_000, window: int = 512,
                        batch_size: int = 32, device: Optional[str] = None, seed: int = 42,
                        local_window: int = 100, local_prior: float = 20.0, n_buckets: int = 10,
                        kmer_order: int = 6):
    """在采样窗口上 teacher-force 模型，返回特征 + 碱基概率。"""
    device = device or str(next(model.parameters()).device)
    text = "".join(ch for ch in sequence.upper() if ch in BASES)
    if len(text) < window + 2:
        raise ValueError("sequence too short for calibration fitting")
    rng = np.random.default_rng(seed)
    n_windows = max(1, int(sample_bases) // int(window))
    max_start = len(text) - window - 1
    starts = rng.integers(0, max_start + 1, size=n_windows)
    model.eval()
    base_cols = [BASE_TO_ID[b] for b in BASES]
    feat_parts: Dict[str, List[np.ndarray]] = {k: [] for k in ("prev", "run", "bucket", "kmer", "target")}
    prob_parts: List[np.ndarray] = []
    batch_inputs: List[List[int]] = []
    batch_texts: List[str] = []

    def flush():
        if not batch_inputs:
            return
        inputs = torch.tensor(batch_inputs, dtype=torch.long, device=device)
        logits = model(inputs)[..., base_cols].float()
        p = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
        for j, seg in enumerate(batch_texts):
            f = _window_features(seg, local_window=local_window, local_prior=local_prior,
                                 n_buckets=n_buckets, kmer_order=kmer_order)
            for key in feat_parts:
                feat_parts[key].append(f[key])
            prob_parts.append(p[j])
        batch_inputs.clear()
        batch_texts.clear()

    for s in starts:
        seg = text[int(s):int(s) + window + 1]
        if any(ch not in BASES for ch in seg):
            continue
        batch_inputs.append([BASE_TO_ID[ch] for ch in seg[:-1]])
        batch_texts.append(seg)
        if len(batch_inputs) >= batch_size:
            flush()
    flush()
    if not prob_parts:
        raise ValueError("no usable calibration windows")
    feats = {k: np.concatenate(v) for k, v in feat_parts.items()}
    probs = np.concatenate(prob_parts, axis=0)
    return feats, probs


def fit_composite_calibration(sequence: str, model, *, sample_bases: int = 500_000,
                              window: int = 512, batch_size: int = 32,
                              device: Optional[str] = None, seed: int = 42,
                              local_window: int = 100, local_prior: float = 20.0,
                              n_buckets: int = 10, kmer_order: int = 6,
                              smooth: float = 1.0, min_shrink_count: float = 50.0,
                              max_bias: float = 3.0,
                              components: Sequence[str] = ALL_COMPONENTS,
                              stats=None) -> CompositeCalibration:
    """在 sequence 上拟合复合校准（必须为训练/验证数据）。"""
    components = tuple(components)
    for name in components:
        if name not in ALL_COMPONENTS:
            raise ValueError("unknown calibration component: " + str(name))
    if stats is not None:
        feats, probs = stats
    else:
        feats, probs = collect_model_probs(
            sequence, model, sample_bases=sample_bases, window=window,
            batch_size=batch_size, device=device, seed=seed, local_window=local_window,
            local_prior=local_prior, n_buckets=n_buckets, kmer_order=kmer_order)
    n = probs.shape[0]
    prev = feats["prev"]; run = feats["run"]; bucket = feats["bucket"]
    kmer = feats["kmer"]; target = feats["target"]
    is_gc = (target == BASE_INDEX["C"]) | (target == BASE_INDEX["G"])
    logp = np.log(np.clip(probs, 1e-12, 1.0))

    cal = CompositeCalibration(kmer_order=kmer_order, local_window=local_window,
                               local_prior=local_prior, n_buckets=n_buckets,
                               components=components)

    if "gc" in components:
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
        cal.global_gc = 0.5 * (lo_g + hi_g)
        logp = logp + cal.global_gc * SIGN[None, :]
        probs = _softmax_rows(logp)
        cal.metadata["target_gc"] = target_gc
        cal.metadata["model_gc"] = float((probs[:, 1] + probs[:, 2]).mean())

    if "local_gc" in components:
        table: Dict[int, float] = {}
        gc_prob = probs[:, 1] + probs[:, 2]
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
            table[b] = delta
        cal.local_gc = table
        if table:
            bias = np.zeros((n, 4))
            for b, d in table.items():
                bias[bucket == b] = 0.5 * d * SIGN[None, :]
            logp = logp + bias
            probs = _softmax_rows(logp)
        cal.metadata["local_gc_train"] = float((probs[:, 1] + probs[:, 2]).mean())

    if "dinuc" in components:
        table = {}
        model_sum = np.zeros((4, 4))
        target_cnt = np.zeros((4, 4))
        for a in range(4):
            mask = prev == a
            if mask.any():
                model_sum[a] = probs[mask].sum(axis=0)
                target_cnt[a] = np.bincount(target[mask], minlength=4)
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
        cal.dinuc = table
        if table:
            mat = np.zeros((4, 4))
            for a, row in table.items():
                mat[BASE_INDEX[a]] = row
            logp = logp + mat[prev]
            probs = _softmax_rows(logp)

    if "kmer" in components:
        n_ctx = 1 << (2 * kmer_order)
        model_sum = np.zeros((n_ctx, 4))
        target_cnt = np.zeros((n_ctx, 4))
        np.add.at(model_sum, kmer, probs)
        np.add.at(target_cnt, kmer, np.eye(4, dtype=np.float64)[target])
        ctx_tot = target_cnt.sum(axis=1)
        nonzero = np.nonzero(ctx_tot)[0]
        table = {}
        for ctx in nonzero:
            cnt = float(ctx_tot[ctx])
            if cnt < 5:
                continue
            m = (model_sum[ctx] + smooth) / (model_sum[ctx].sum() + smooth * 4)
            t = (target_cnt[ctx] + smooth) / (cnt + smooth * 4)
            delta = np.log(t / m)
            delta *= cnt / (cnt + min_shrink_count)
            delta = np.clip(delta, -max_bias, max_bias)
            key = "".join(BASES[(int(ctx) >> (2 * (kmer_order - 1 - i))) & 3] for i in range(kmer_order))
            table[key] = [float(x) for x in delta]
        cal.kmer = table
        if table:
            mat = np.zeros((n_ctx, 4))
            for key, row in table.items():
                idx = 0
                for c in key:
                    idx = (idx << 2) | BASE_INDEX[c]
                mat[idx] = row
            logp = logp + mat[kmer]
            probs = _softmax_rows(logp)

    cal.metadata.update({
        "sample_bases": int(n), "window": int(window), "seed": int(seed),
        "smooth": float(smooth), "min_shrink_count": float(min_shrink_count),
        "max_bias": float(max_bias),
    })
    return cal


__all__ = ["CompositeCalibration", "ALL_COMPONENTS", "collect_model_probs",
           "fit_composite_calibration"]

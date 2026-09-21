"""仅用于验证的二核苷酸校准，针对 DNA LM。

adjust() 钩子加入按前一碱基索引的 logit 偏置，使模型的局部二核苷酸分布
更接近留出的 T2T。偏置仅在训练/验证数据上拟合；留出的测试染色体绝不
影响拟合出的参数。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Dict, List, Optional, Sequence

import torch

from .dna_lm import BASES, BASE_TO_ID, DNA_LM, DNALMScorer

EPS = 1e-6
BASE_INDEX = {b: i for i, b in enumerate(BASES)}


def _counts(sequence: str) -> Dict[str, Dict[str, int]]:
    table = {a: {b: 0 for b in BASES} for a in BASES}
    prev = None
    for ch in sequence:
        if prev is not None:
            table[prev][ch] += 1
        prev = ch
    return table


class DinucleotideBias:
    """从留出风格样本学习到的按前一碱基索引的 logit 偏置。"""

    def __init__(self, bias: Optional[Dict[str, List[float]]] = None, metadata: Optional[dict] = None):
        self.bias: Dict[str, List[float]] = bias or {a: [0.0] * 4 for a in BASES}
        self.meta = metadata or {}

    def adjust(self, values: Sequence[float], context: str = "") -> List[float]:
        prev = context[-1] if context else ""
        row = self.bias.get(prev, [0.0, 0.0, 0.0, 0.0])
        return [float(v) + r for v, r in zip(values, row)]

    def to_dict(self) -> dict:
        return {"version": "dinucleotide_bias_v1", "bias": self.bias,
                "metadata": self.meta}

    @classmethod
    def from_dict(cls, blob: dict) -> "DinucleotideBias":
        return cls(blob.get("bias"), blob.get("metadata"))

    def metadata(self) -> dict:
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return {"kind": "dinucleotide", "hash": hashlib.sha256(payload.encode()).hexdigest(),
                **self.meta}

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path) -> "DinucleotideBias":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


@torch.no_grad()
def fit_dinucleotide_bias(sequence: str, model: DNA_LM, *, sample_bases: int = 200_000,
                          window: int = 512, batch_size: int = 16,
                          device: Optional[str] = None, smooth: float = 1.0,
                          seed: int = 42) -> DinucleotideBias:
    """估计 logit 偏置，使 softmax(model logits + bias) 匹配样本。"""
    if len(sequence) < window + 1:
        raise ValueError("sequence too short for calibration fitting")
    device = device or str(next(model.parameters()).device)
    rng = random.Random(seed)
    text = sequence.upper()
    max_start = len(text) - window - 1
    starts = [rng.randrange(0, max_start + 1) for _ in range(max(1, sample_bases // window))]
    offsets = []
    window_ids = []
    targets = []
    for s in starts:
        seg = text[s:s + window + 1]
        if any(ch not in BASES for ch in seg):
            continue
        window_ids.append([BASE_TO_ID[ch] for ch in seg[:-1]])
        targets.append([BASE_TO_ID[ch] for ch in seg[1:]])
        offsets.append(seg)
    if not window_ids:
        return DinucleotideBias()
    model.eval()
    model_probs = {a: [0.0] * 4 for a in BASES}
    target_counts = {a: [0] * 4 for a in BASES}
    for i in range(0, len(window_ids), batch_size):
        chunk = window_ids[i:i + batch_size]
        inputs = torch.tensor(chunk, dtype=torch.long, device=device)
        logits = model(inputs)
        probs = torch.softmax(logits[..., [BASE_TO_ID[b] for b in BASES]], dim=-1).cpu()
        for j, seg in enumerate(offsets[i:i + batch_size]):
            for pos in range(len(seg) - 1):
                prev = seg[pos]
                target_counts[prev][BASE_INDEX[seg[pos + 1]]] += 1
                for b in range(4):
                    model_probs[prev][b] += float(probs[j, pos, b])
    bias: Dict[str, List[float]] = {}
    target_freq: Dict[str, List[float]] = {}
    model_freq: Dict[str, List[float]] = {}
    for a in BASES:
        t = [target_counts[a][b] + smooth for b in range(4)]
        m = [model_probs[a][b] + smooth for b in range(4)]
        ts, ms = sum(t), sum(m)
        target_freq[a] = [x / ts for x in t]
        model_freq[a] = [x / ms for x in m]
        bias[a] = [math.log(target_freq[a][b] / model_freq[a][b]) for b in range(4)]
    meta = {"sample_bases": len(offsets) * window, "windows": len(offsets),
            "window": window, "smooth": smooth, "seed": seed,
            "target_dinucleotide": target_freq, "model_dinucleotide": model_freq}
    return DinucleotideBias(bias, meta)


__all__ = ["DinucleotideBias", "fit_dinucleotide_bias"]

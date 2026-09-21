"""因果 DNA 语言模型的 next-base 评估指标。"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .dna_lm import VOCAB_SIZE, encode_bases
from .dna_dataset import DNAWindowDataset


@torch.no_grad()
def evaluate_model(model, dataset: DNAWindowDataset, *, batch_size: int = 8,
                   device: Optional[str] = None, limit_batches: Optional[int] = None) -> Dict[str, float]:
    """在窗口集上返回 CE、NLL、PPL、next-base 准确率和 bits/base。"""
    device = device or str(next(model.parameters()).device)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    batches = 0
    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                               reduction="sum", ignore_index=-100)
        valid = labels != -100
        total_loss += float(loss)
        total_correct += int(((logits.argmax(-1) == labels) & valid).sum())
        total_tokens += int(valid.sum())
        batches += 1
        if limit_batches is not None and batches >= limit_batches:
            break
    mean_loss = total_loss / max(1, total_tokens)
    return {"ce_nats": mean_loss, "nll_nats": mean_loss,
            "ppl": math.exp(min(mean_loss, 50.0)),
            "accuracy": total_correct / max(1, total_tokens),
            "bits_per_base": mean_loss / math.log(2.0),
            "tokens": total_tokens, "batches": batches}


@torch.no_grad()
def sequence_next_base_stats(model, sequence: str, *, window: int = 2048,
                             batch_size: int = 8, device: Optional[str] = None) -> Dict[str, float]:
    """用不重叠的内部窗口对一个 contig 序列评分。"""
    if len(sequence) < window + 1:
        raise ValueError("sequence shorter than one window")
    ids = torch.tensor(encode_bases(sequence), dtype=torch.long)
    device = device or str(next(model.parameters()).device)
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    starts = list(range(0, len(sequence) - window, window))
    for i in range(0, len(starts), batch_size):
        block = starts[i:i + batch_size]
        inputs = torch.stack([ids[s:s + window] for s in block]).to(device)
        labels = torch.stack([ids[s + 1:s + window + 1] for s in block]).to(device)
        logits = model(inputs)
        total_loss += float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                                             reduction="sum", ignore_index=-100))
        valid = labels != -100
        total_correct += int(((logits.argmax(-1) == labels) & valid).sum())
        total_tokens += int(valid.sum())
    mean_loss = total_loss / max(1, total_tokens)
    return {"ce_nats": mean_loss, "ppl": math.exp(min(mean_loss, 50.0)),
            "accuracy": total_correct / max(1, total_tokens),
            "bits_per_base": mean_loss / math.log(2.0), "tokens": total_tokens}


__all__ = ["evaluate_model", "sequence_next_base_stats"]

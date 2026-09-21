"""真实 vs 编码 DNA 的隐写分析检测器。

提供两个独立的检测器族：一个固定的 k-mer 频谱模型配梯度提升树 / MLP
head，以及一个字符级 CNN。数据按组（染色体、image id 或
生成种子）划分，使某个 payload 变体不会在检测器 train 与 test
之间泄漏。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .metrics import cpg_observed_expected, gc_content, homopolymer_distribution, low_complexity_fraction

BASES = "ACGT"
K_VALUES_DEFAULT = (1, 2, 3, 4)


def _all_kmers(k: int) -> List[str]:
    out = [""]
    for _ in range(k):
        out = [prefix + b for prefix in out for b in BASES]
    return out


def kmer_features(sequence: str, k_values: Iterable[int] = K_VALUES_DEFAULT,
                  extras: bool = True) -> np.ndarray:
    seq = "".join(ch for ch in sequence.upper() if ch in BASES)
    feats: List[float] = []
    for k in k_values:
        counts = {kmer: 0 for kmer in _all_kmers(int(k))}
        for i in range(len(seq) - int(k) + 1):
            counts[seq[i:i + int(k)]] += 1
        total = sum(counts.values()) or 1
        feats.extend(counts[kmer] / total for kmer in _all_kmers(int(k)))
    if extras:
        hom = homopolymer_distribution(seq, 24)
        hom_keys = sorted(hom)
        max_run = max((int(x) for x in hom_keys), default=0)
        mean_run = sum(int(x) * v for x, v in hom.items()) if hom else 0.0
        feats.extend([
            gc_content(seq),
            float(np.nan_to_num(cpg_observed_expected(seq), nan=0.0)),
            mean_run,
            float(max_run),
            low_complexity_fraction(seq),
            math.log1p(len(seq)),
        ])
    return np.asarray(feats, dtype=np.float64)


def feature_matrix(sequences: Sequence[str], k_values: Iterable[int] = K_VALUES_DEFAULT) -> np.ndarray:
    return np.stack([kmer_features(s, k_values) for s in sequences]) if sequences else np.zeros((0, 0))


@dataclass
class DetectorConfig:
    k_values: Tuple[int, ...] = K_VALUES_DEFAULT
    test_fraction: float = 0.3
    val_fraction: float = 0.2
    seed: int = 42
    cnn_length: int = 512
    cnn_epochs: int = 15
    cnn_batch_size: int = 16
    cnn_lr: float = 1e-3
    device: str = "auto"

    def __post_init__(self) -> None:
        if not 0 < self.test_fraction < 1:
            raise ValueError("test_fraction must be in (0,1)")
        if not 0 <= self.val_fraction < 1:
            raise ValueError("val_fraction must be in [0,1)")


def grouped_split(groups: Sequence, *, labels: Optional[Sequence] = None,
                  seed: int = 42, test_fraction: float = 0.3,
                  val_fraction: float = 0.2) -> Tuple[List[int], List[int], List[int]]:
    """划分索引，使每个组恰好落在一个 split 中。

    当提供 labels 时，组按类别分别划分，使每个
    split 都保留两个类别（否则负样本组数过少可能使
    test split 只剩单一类别，AUC 因而未定义）。
    """
    rng = np.random.default_rng(seed)
    test_groups, val_groups = set(), set()
    if labels is None:
        unique = sorted(set(groups))
        rng.shuffle(unique)
        n = len(unique)
        n_test = max(1, int(round(n * test_fraction)))
        n_val = max(0, int(round(n * val_fraction)))
        test_groups = set(unique[:n_test])
        val_groups = set(unique[n_test:n_test + n_val])
    else:
        if len(labels) != len(groups):
            raise ValueError("labels must align with groups")
        by_label: Dict[object, set] = {}
        for group, label in zip(groups, labels):
            by_label.setdefault(label, set()).add(group)
        for label in sorted(by_label, key=str):
            ordered = sorted(by_label[label])
            rng.shuffle(ordered)
            n = len(ordered)
            if n <= 1:
                continue
            n_test = max(1, int(round(n * test_fraction)))
            n_val = max(0, int(round(n * val_fraction)))
            while n - n_test - n_val < 1 and (n_test > 1 or n_val > 0):
                if n_val > 0:
                    n_val -= 1
                elif n_test > 1:
                    n_test -= 1
            test_groups.update(ordered[:n_test])
            val_groups.update(ordered[n_test:n_test + n_val])
    train, val, test = [], [], []
    for i, g in enumerate(groups):
        if g in test_groups:
            test.append(i)
        elif g in val_groups:
            val.append(i)
        else:
            train.append(i)
    return train, val, test


def bootstrap_auc_ci(y_true: Sequence[int], scores: Sequence[float], *, n_boot: int = 1000,
                     seed: int = 42, alpha: float = 0.05) -> Tuple[float, float]:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    if len(set(y.tolist())) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx].tolist())) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], s[idx]))
    aucs = np.asarray(aucs)
    if aucs.size == 0:
        return (float("nan"), float("nan"))
    return tuple(float(x) for x in np.quantile(aucs, [alpha / 2, 1 - alpha / 2]))


def classification_metrics(y_true: Sequence[int], scores: Sequence[float],
                           threshold: float = 0.5) -> Dict[str, float]:
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    pred = (s >= threshold).astype(int)
    auc = float(roc_auc_score(y, s)) if len(set(y.tolist())) > 1 else float("nan")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"auc": auc, "max_auc": float(max(auc, 1 - auc)) if auc == auc else float("nan"),
            "accuracy": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def train_kmer_detector(positives: Sequence[str], negatives: Sequence[str], *,
                        groups: Optional[Sequence] = None, config: Optional[DetectorConfig] = None):
    """用 grouped splits 训练一个 k-mer + 梯度提升树检测器。"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    cfg = config or DetectorConfig()
    sequences = list(positives) + list(negatives)
    labels = [1] * len(positives) + [0] * len(negatives)
    if groups is None:
        groups = [i for i in range(len(sequences))]
    if len(groups) != len(sequences):
        raise ValueError("groups must align with positives+negatives")
    X = feature_matrix(sequences, cfg.k_values)
    y = np.asarray(labels)
    train_idx, val_idx, test_idx = grouped_split(groups, labels=y, seed=cfg.seed,
                                                 test_fraction=cfg.test_fraction,
                                                 val_fraction=cfg.val_fraction)
    model = HistGradientBoostingClassifier(random_state=cfg.seed, max_iter=300,
                                           learning_rate=0.06, max_leaf_nodes=31,
                                           l2_regularization=1.0)
    model.fit(X[train_idx], y[train_idx])
    report = {"n_pos": len(positives), "n_neg": len(negatives),
              "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
              "feature_dim": int(X.shape[1]), "k_values": list(cfg.k_values),
              "splits": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)}}
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        if not idx:
            continue
        scores = model.predict_proba(X[idx])[:, 1]
        metrics = classification_metrics(y[idx], scores)
        lo, hi = bootstrap_auc_ci(y[idx], scores, seed=cfg.seed)
        metrics["auc_ci95"] = [lo, hi]
        report[name] = metrics
    return model, report


def train_mlp_detector(positives: Sequence[str], negatives: Sequence[str], *,
                       groups: Optional[Sequence] = None, config: Optional[DetectorConfig] = None):
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    cfg = config or DetectorConfig()
    sequences = list(positives) + list(negatives)
    labels = [1] * len(positives) + [0] * len(negatives)
    if groups is None:
        groups = [i for i in range(len(sequences))]
    X = feature_matrix(sequences, cfg.k_values)
    y = np.asarray(labels)
    train_idx, val_idx, test_idx = grouped_split(groups, labels=y, seed=cfg.seed,
                                                 test_fraction=cfg.test_fraction,
                                                 val_fraction=cfg.val_fraction)
    model = make_pipeline(StandardScaler(),
                          MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                                        random_state=cfg.seed, early_stopping=True))
    model.fit(X[train_idx], y[train_idx])
    report = {"n_pos": len(positives), "n_neg": len(negatives), "feature_dim": int(X.shape[1])}
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        if not idx:
            continue
        scores = model.predict_proba(X[idx])[:, 1]
        metrics = classification_metrics(y[idx], scores)
        lo, hi = bootstrap_auc_ci(y[idx], scores, seed=cfg.seed)
        metrics["auc_ci95"] = [lo, hi]
        report[name] = metrics
    return model, report


def one_hot_encode(sequence: str, length: int) -> np.ndarray:
    mapping = {b: i for i, b in enumerate(BASES)}
    arr = np.zeros((4, int(length)), dtype=np.float32)
    seq = sequence.upper()[:int(length)]
    for i, ch in enumerate(seq):
        if ch in mapping:
            arr[mapping[ch], i] = 1.0
    return arr


class CharCNN(nn.Module):
    """用于真实 vs 编码分类的小型字符级 CNN。"""

    def __init__(self, channels: Tuple[int, ...] = (32, 64, 128), dropout: float = 0.3):
        super().__init__()
        layers: List[nn.Module] = []
        in_ch = 4
        for out_ch in channels:
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=8, padding=4))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool1d(2))
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_ch * 2, 64), nn.ReLU(inplace=True),
                                  nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(pooled).squeeze(-1)


def train_cnn_detector(positives: Sequence[str], negatives: Sequence[str], *,
                       groups: Optional[Sequence] = None, config: Optional[DetectorConfig] = None):
    cfg = config or DetectorConfig()
    device = "cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device)
    sequences = list(positives) + list(negatives)
    labels = np.asarray([1] * len(positives) + [0] * len(negatives), dtype=np.float32)
    if groups is None:
        groups = list(range(len(sequences)))
    train_idx, val_idx, test_idx = grouped_split(groups, labels=labels, seed=cfg.seed,
                                                 test_fraction=cfg.test_fraction,
                                                 val_fraction=cfg.val_fraction)
    X = np.stack([one_hot_encode(s, cfg.cnn_length) for s in sequences])
    model = CharCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.cnn_lr)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(labels, dtype=torch.float32)
    rng = np.random.default_rng(cfg.seed)
    for epoch in range(cfg.cnn_epochs):
        model.train()
        order = np.array(train_idx)[rng.permutation(len(train_idx))]
        for i in range(0, len(order), cfg.cnn_batch_size):
            batch = order[i:i + cfg.cnn_batch_size]
            xb = Xt[batch].to(device)
            yb = yt[batch].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            loss.backward()
            optimizer.step()
    model.eval()
    report = {"n_pos": len(positives), "n_neg": len(negatives), "cnn_length": cfg.cnn_length,
              "epochs": cfg.cnn_epochs}

    def scores(idx):
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), cfg.cnn_batch_size):
                xb = Xt[idx[i:i + cfg.cnn_batch_size]].to(device)
                out.extend(torch.sigmoid(model(xb)).cpu().tolist())
        return np.asarray(out)

    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        if not idx:
            continue
        s = scores(np.array(idx))
        metrics = classification_metrics(labels[idx], s)
        lo, hi = bootstrap_auc_ci(labels[idx], s, seed=cfg.seed)
        metrics["auc_ci95"] = [lo, hi]
        report[name] = metrics
    return model, report


__all__ = [
    "K_VALUES_DEFAULT", "kmer_features", "feature_matrix", "DetectorConfig",
    "grouped_split", "bootstrap_auc_ci", "classification_metrics",
    "train_kmer_detector", "train_mlp_detector", "CharCNN", "train_cnn_detector",
    "one_hot_encode",
]

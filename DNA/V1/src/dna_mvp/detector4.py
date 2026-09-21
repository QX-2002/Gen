"""MVP4 第一阶段的高阶检测器。

本模块是增量式的：它 **不** 修改 'dna_mvp.detector'（MVP3），
而是复用它按组划分、bootstrap CI、指标以及 MVP2/MVP3 的 k-mer /
MLP / CNN 训练器。它新增了

* :class:'CharTransformer' —— 用于真实 vs 编码 DNA 分类的字符级
  Transformer 编码器，
* :func:'build_views' —— 针对单条序列的 MVP3 诊断视图分解
  （full / prefix / body / mask / block boundary / ECC-data），
* :func:'grouped_split_compatible' —— 用于 'dataset.jsonl' 中
  多字段分组（multi-field groups）的可哈希元组适配器，
* :func:'train_transformer_detector' —— 对齐
  :func:'dna_mvp.detector.train_cnn_detector' 的 grouped-split 训练循环，
* :func:'length_only_probe' —— 仅凭序列长度得到的 AUC，
* :func:'evaluate_views' —— 在每个视图上评估每个检测器并返回
  嵌套的 '{view: {detector: metrics}}' 映射。

报告的 AUC 始终来自留出的 grouped test split。
"""
from __future__ import annotations

import json
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn

from .detector import (
    CharCNN,
    DetectorConfig,
    bootstrap_auc_ci,
    classification_metrics,
    feature_matrix,
    grouped_split,
    kmer_features,
    one_hot_encode,
    train_cnn_detector,
    train_kmer_detector,
    train_mlp_detector,
)

BASES = "ACGT"

# build_views 产生的键。顺序只对报告有影响。
VIEW_KEYS_ALL: Tuple[str, ...] = (
    "full", "prefix_8", "prefix_32",
    "body_8", "body_32", "body_64", "body_128",
    "mask_025", "mask_050",
    "block_start", "block_end",
)


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class Detector4Config:
    """MVP4 检测器套件的配置（DetectorConfig 的超集）。"""

    # 共享
    seed: int = 42
    test_fraction: float = 0.3
    val_fraction: float = 0.2
    device: str = "auto"
    # k-mer / MLP
    k_values: Tuple[int, ...] = (1, 2, 3, 4)
    # CNN
    cnn_length: int = 512
    cnn_epochs: int = 15
    cnn_batch_size: int = 16
    cnn_lr: float = 1e-3
    # Transformer
    transformer_epochs: int = 20
    transformer_batch_size: int = 16
    transformer_lr: float = 1e-3
    transformer_d_model: int = 96
    transformer_heads: int = 4
    transformer_layers: int = 3
    transformer_dropout: float = 0.2

    def as_detector_config(self) -> DetectorConfig:
        return DetectorConfig(
            k_values=self.k_values,
            test_fraction=self.test_fraction,
            val_fraction=self.val_fraction,
            seed=self.seed,
            cnn_length=self.cnn_length,
            cnn_epochs=self.cnn_epochs,
            cnn_batch_size=self.cnn_batch_size,
            cnn_lr=self.cnn_lr,
            device=self.device,
        )


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


# ---------------------------------------------------------------------------
# 视图构建
# ---------------------------------------------------------------------------
def _mask_span(seq: str, frac: float, seed: int) -> str:
    """删除一段确定性的连续区间，长度为 round(frac*L)。"""
    length = len(seq)
    if length == 0:
        return seq
    span = max(1, min(int(round(frac * length)), length))
    salt = zlib.crc32(seq.encode("ascii", "ignore")) & 0xFFFFFFFF
    rng = np.random.default_rng([int(seed), int(salt)])
    start = int(rng.integers(0, length - span + 1))
    return seq[:start] + seq[start + span:]


def build_views(sequence: str, *, prefix: int = 32, body: int = 128,
                block_len: Optional[int] = None, seed: int = 42,
                ecc_len: int = 64,
                mask_fracs: Sequence[float] = (0.25, 0.50)) -> Dict[str, str]:
    """为单条序列构建 MVP3/MVP4 诊断视图。

    语义在重叠处与 'scripts/mvp3_diag_views.py' 保持一致：

    * prefix_n  -> sequence[:n]
    * body_n    -> sequence[n:]  (trim the first n bases)
    * mask_XXX  -> 删除一段 XXX 比例的随机连续区间
      (deterministic per sequence and seed)

    block_start / block_end 在给定 block_len 时保留 block_len 个碱基的
    首个 / 末个窗口，否则保留首个 / 末个 112 个碱基。当给定
    block_len 时还会加入 ecc（最后 ecc_len 个碱基）和 data（其前面的
    全部内容）。
    """
    seq = sequence
    length = len(seq)
    views: Dict[str, str] = {
        "full": seq,
        "prefix_8": seq[:8],
        "prefix_32": seq[:max(0, int(prefix))],
        "body_8": seq[8:],
        "body_32": seq[32:],
        "body_64": seq[64:],
        "body_128": seq[max(0, int(body)):],
    }
    for frac in mask_fracs:
        name = "mask_%03d" % int(round(float(frac) * 100))
        views[name] = _mask_span(seq, float(frac), int(seed))
    window = int(block_len) if block_len else 112
    window = max(1, window)
    views["block_start"] = seq[:window]
    views["block_end"] = seq[-window:] if length >= window else seq
    if block_len is not None:
        e = max(1, int(ecc_len))
        views["ecc"] = seq[-e:] if length >= e else seq
        views["data"] = seq[:-e] if length > e else ""
    return views


# ---------------------------------------------------------------------------
# grouped split 适配器
# ---------------------------------------------------------------------------
def to_group_tuple(group):
    """将 JSON 分组（list / 嵌套 list）转换为可哈希 tuple。

    叶子标量保持原样；只有 list/tuple 容器会变成 tuple。
    """
    if isinstance(group, (list, tuple)):
        return tuple(to_group_tuple(g) for g in group)
    return group


def grouped_split_compatible(groups: Sequence, *, labels: Sequence[int],
                             seed: int = 42, test_fraction: float = 0.3,
                             val_fraction: float = 0.2) -> Tuple[List[int], List[int], List[int]]:
    """对 dna_mvp.detector.grouped_split 的可哈希 tuple 包装。"""
    hashable = [to_group_tuple(g) for g in groups]
    return grouped_split(hashable, labels=list(labels), seed=seed,
                         test_fraction=test_fraction, val_fraction=val_fraction)


# ---------------------------------------------------------------------------
# length-only 探针
# ---------------------------------------------------------------------------
def length_only_probe(sequences: Sequence[str], labels: Sequence[int]) -> float:
    """仅凭序列长度得到的 AUC（score = length，>0.5 表示更长 -> 正类）。"""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(labels)
    if len(set(y.tolist())) < 2:
        return float("nan")
    scores = np.asarray([len(s) for s in sequences], dtype=np.float64)
    if float(scores.std()) == 0.0:
        return 0.5
    try:
        return float(roc_auc_score(y, scores))
    except ValueError:
        return float("nan")


def length_only_probe_max(sequences: Sequence[str], labels: Sequence[int]) -> float:
    """与方向无关的长度可分性：max(auc, 1-auc)。"""
    auc = length_only_probe(sequences, labels)
    if auc != auc:
        return float("nan")
    return float(max(auc, 1.0 - auc))


# ---------------------------------------------------------------------------
# CharTransformer
# ---------------------------------------------------------------------------
class CharTransformer(nn.Module):
    """用于真实 vs 编码分类的字符级 Transformer 编码器。

    Parameters
    ----------
    d_model:
        embedding 宽度（默认 96）。
    nhead:
        attention 头数（默认 4）。
    num_layers:
        TransformerEncoder 层数（默认 3）。
    dropout:
        编码器与 pooling head 中使用的 dropout（默认 0.2）。
    max_len:
        学习式位置 embedding 支持的最大序列长度。
    """

    def __init__(self, d_model: int = 96, nhead: int = 4, num_layers: int = 3,
                 dropout: float = 0.2, max_len: int = 2048,
                 dim_feedforward: Optional[int] = None):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.d_model = int(d_model)
        self.max_len = int(max_len)
        self.input_proj = nn.Linear(4, self.d_model)
        self.pos_embed = nn.Embedding(self.max_len, self.d_model)
        nn.init.normal_(self.pos_embed.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=int(nhead),
            dim_feedforward=int(dim_feedforward or 4 * self.d_model),
            dropout=float(dropout), activation="gelu", batch_first=True,
            norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(num_layers))
        self.head = nn.Sequential(
            nn.Dropout(float(dropout)),
            nn.Linear(2 * self.d_model, 64),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 接受 (B,4,L) one-hot、(B,L,4) one-hot 或 (B,L) 整数索引。
        if x.dim() == 2:
            x = torch.nn.functional.one_hot(x.long(), num_classes=4).to(torch.float32)
        if x.dim() != 3:
            raise ValueError("CharTransformer expects (B,4,L), (B,L,4) or (B,L)")
        if x.shape[1] == 4 and x.shape[2] != 4:
            x = x.transpose(1, 2)
        x = x.to(self.input_proj.weight.dtype)
        length = x.shape[1]
        if length > self.max_len:
            x = x[:, :self.max_len, :]
            length = self.max_len
        h = self.input_proj(x)
        pos = torch.arange(length, device=x.device).unsqueeze(0)
        h = h + self.pos_embed(pos)
        h = self.encoder(h)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1)
        return self.head(pooled).squeeze(-1)


# ---------------------------------------------------------------------------
# transformer 训练循环
# ---------------------------------------------------------------------------
def _batched_scores(model: nn.Module, X: torch.Tensor, device: str,
                    batch_size: int) -> np.ndarray:
    model.eval()
    out: List[float] = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = X[i:i + batch_size].to(device)
            out.extend(torch.sigmoid(model(xb)).detach().cpu().tolist())
    return np.asarray(out, dtype=np.float64)


def train_transformer_detector(positives: Sequence[str], negatives: Sequence[str], *,
                               groups: Optional[Sequence] = None,
                               config: Optional[Union[Detector4Config, DetectorConfig]] = None):
    """用 grouped splits 训练 CharTransformer。

    返回 (model, report)，其中 report 的形状与
    dna_mvp.detector.train_cnn_detector 一致（含 auc_ci95 的 train/val/test 指标）。
    """
    if isinstance(config, Detector4Config):
        cfg = config
    elif isinstance(config, DetectorConfig):
        cfg = Detector4Config(seed=config.seed, test_fraction=config.test_fraction,
                              val_fraction=config.val_fraction, device=config.device)
    elif config is None:
        cfg = Detector4Config()
    else:
        raise TypeError("config must be a Detector4Config or DetectorConfig")

    device = resolve_device(cfg.device)
    sequences = list(positives) + list(negatives)
    labels = np.asarray([1] * len(positives) + [0] * len(negatives), dtype=np.float32)
    if not sequences:
        raise ValueError("no sequences supplied")
    if groups is None:
        groups = list(range(len(sequences)))
    if len(groups) != len(sequences):
        raise ValueError("groups must align with positives+negatives")
    hashable_groups = [to_group_tuple(g) for g in groups]

    train_idx, val_idx, test_idx = grouped_split(
        hashable_groups, labels=labels, seed=cfg.seed,
        test_fraction=cfg.test_fraction, val_fraction=cfg.val_fraction)

    input_length = max(len(s) for s in sequences)
    X = np.stack([one_hot_encode(s, input_length) for s in sequences])
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(labels, dtype=torch.float32)

    torch.manual_seed(cfg.seed)
    model = CharTransformer(d_model=cfg.transformer_d_model, nhead=cfg.transformer_heads,
                            num_layers=cfg.transformer_layers,
                            dropout=cfg.transformer_dropout,
                            max_len=max(64, input_length)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.transformer_lr,
                                  weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(cfg.seed)
    bs = int(cfg.transformer_batch_size)

    for _epoch in range(int(cfg.transformer_epochs)):
        model.train()
        order = np.array(train_idx)[rng.permutation(len(train_idx))]
        for i in range(0, len(order), bs):
            batch = order[i:i + bs]
            xb = Xt[batch].to(device)
            yb = yt[batch].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    n_params = int(sum(p.numel() for p in model.parameters()))
    report = {
        "n_pos": len(positives), "n_neg": len(negatives),
        "input_length": int(input_length), "epochs": int(cfg.transformer_epochs),
        "feature_dim": int(2 * cfg.transformer_d_model),
        "model_params": n_params,
        "splits": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
    }
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        if not idx:
            continue
        s = _batched_scores(model, Xt[np.array(idx)], device, bs)
        metrics = classification_metrics(labels[idx], s)
        lo, hi = bootstrap_auc_ci(labels[idx], s, seed=cfg.seed)
        metrics["auc_ci95"] = [lo, hi]
        report[name] = metrics
    return model, report


# ---------------------------------------------------------------------------
# 数据集 IO / 评估
# ---------------------------------------------------------------------------
def load_rows(dataset: Union[str, Path, Sequence[Mapping]]) -> List[dict]:
    if isinstance(dataset, (str, Path)):
        rows: List[dict] = []
        with open(dataset, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                rows.append({"seq": row["seq"], "label": int(row["label"]),
                             "group": row.get("group", [])})
        return rows
    rows = []
    for row in dataset:
        rows.append({"seq": row["seq"], "label": int(row.get("label", 0)),
                     "group": row.get("group", [])})
    return rows


def evaluate_views(dataset: Union[str, Path, Sequence[Mapping]], *,
                   views: Optional[Sequence[str]] = None,
                   detectors: Sequence[str] = ("kmer", "mlp", "cnn", "transformer"),
                   config: Optional[Detector4Config] = None,
                   max_len: int = 0, block_len: Optional[int] = None,
                   seed: int = 42) -> Dict[str, Dict[str, dict]]:
    """在每个视图上评估每个检测器。

    返回 {view: {detector: metrics}}。每个检测器 dict 包含
    grouped-split 的 train/val/test 指标（AUC、CI、F1、accuracy、每个 split 的 n）、
    公共截断长度、运行秒数以及 length-only AUC。
    """
    cfg = config or Detector4Config(seed=seed)
    rows = load_rows(dataset)
    if not rows:
        raise ValueError("empty dataset")
    labels = [r["label"] for r in rows]
    groups = [to_group_tuple(r["group"]) for r in rows]
    det_cfg = cfg.as_detector_config()
    # 规范 split：每个 trainer 都从相同的
    # groups/labels/seed/fractions 重新计算，因此各 split 计数与视图无关。
    _canon = grouped_split(groups, labels=np.asarray(labels), seed=cfg.seed,
                           test_fraction=cfg.test_fraction,
                           val_fraction=cfg.val_fraction)

    if views is None:
        views = list(VIEW_KEYS_ALL)
    # 为每一行物化所请求的视图。
    per_row_views = [build_views(r["seq"], block_len=block_len, seed=seed) for r in rows]
    present = [v for v in views if all(v in pv for pv in per_row_views)]
    missing = [v for v in views if v not in present]
    if missing:
        raise KeyError("view(s) not available: %s" % ", ".join(missing))

    out: Dict[str, Dict[str, dict]] = {}
    for view in present:
        seqs = [pv[view] for pv in per_row_views]
        pos_len = [len(s) for s, l in zip(seqs, labels) if l == 1]
        neg_len = [len(s) for s, l in zip(seqs, labels) if l == 0]
        common = int(min(min(pos_len), min(neg_len)))
        if max_len and max_len > 0:
            common = int(min(common, max_len))
        common = max(1, common)
        truncated = [s[:common] for s in seqs]
        positives = [s for s, l in zip(truncated, labels) if l == 1]
        negatives = [s for s, l in zip(truncated, labels) if l == 0]
        length_auc = length_only_probe(seqs, labels)
        length_auc_max = length_only_probe_max(seqs, labels)
        out[view] = {
            "_meta": {
                "common_length": common,
                "n_pos": len(positives), "n_neg": len(negatives),
                "mean_length_pos": float(np.mean(pos_len)),
                "mean_length_neg": float(np.mean(neg_len)),
                "length_only_auc": length_auc,
                "length_only_auc_max": length_auc_max,
                "length_only_auc_truncated": length_only_probe(truncated, labels),
            }
        }
        for det in detectors:
            t0 = time.perf_counter()
            if det == "kmer":
                model, rep = train_kmer_detector(positives, negatives, groups=groups,
                                                 config=det_cfg)
            elif det == "mlp":
                model, rep = train_mlp_detector(positives, negatives, groups=groups,
                                                config=det_cfg)
            elif det == "cnn":
                cnn_cfg = DetectorConfig(k_values=det_cfg.k_values,
                                         test_fraction=det_cfg.test_fraction,
                                         val_fraction=det_cfg.val_fraction,
                                         seed=det_cfg.seed,
                                         cnn_length=common, cnn_epochs=cfg.cnn_epochs,
                                         cnn_batch_size=cfg.cnn_batch_size,
                                         cnn_lr=cfg.cnn_lr, device=cfg.device)
                model, rep = train_cnn_detector(positives, negatives, groups=groups,
                                                config=cnn_cfg)
            elif det == "transformer":
                model, rep = train_transformer_detector(positives, negatives,
                                                        groups=groups, config=cfg)
            else:
                raise ValueError("unknown detector: %s" % det)
            rep = dict(rep)
            rep.setdefault("n_train", len(_canon[0]))
            rep.setdefault("n_val", len(_canon[1]))
            rep.setdefault("n_test", len(_canon[2]))
            if rep.get("feature_dim") is None:
                if det == "cnn":
                    convs = [m for m in model.modules() if isinstance(m, nn.Conv1d)]
                    rep["feature_dim"] = int(2 * convs[-1].out_channels) if convs else None
                else:
                    rep["feature_dim"] = None
            test = rep.get("test", {}) or {}
            rep["test_auc"] = test.get("auc")
            rep["auc_ci95"] = test.get("auc_ci95")
            rep["f1"] = test.get("f1")
            rep["accuracy"] = test.get("accuracy")
            rep["runtime_s"] = float(time.perf_counter() - t0)
            rep["common_length"] = common
            rep["length_only_auc"] = length_auc
            rep["length_only_auc_max"] = length_auc_max
            rep["view"] = view
            out[view][det] = rep
    return out


__all__ = [
    "CharTransformer", "Detector4Config", "build_views", "to_group_tuple",
    "grouped_split_compatible", "length_only_probe", "length_only_probe_max",
    "train_transformer_detector", "evaluate_views", "load_rows", "resolve_device",
    "VIEW_KEYS_ALL", "CharCNN", "feature_matrix", "kmer_features",
]

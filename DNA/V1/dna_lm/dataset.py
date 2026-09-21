"""Contig 归一化、train/val/test 划分与窗口数据集。

划分策略（默认，确定性）
-------------------------------------
- validation: ``chr21``
- test:       ``chr22``
- train:      其余所有规范核染色体（chr1..chr20、chrX、
  chrY，除非 ``include_sex_in_train=False``）
- ``chrM`` 默认被排除；非规范 contig（decoy、alt、
  unplaced、...）会被排除并记录。

窗口
-------
- 一个样本是 ``context_length + 1`` 个碱基的连续窗口；训练对为
  ``input = seq[0:context_length]``、
  ``target = seq[1:context_length+1]``（严格的单碱基右移）。
- 窗口从不跨越 contig 边界。
- 训练窗口随机采样但**可复现**：窗口列表用 ``random.Random((seed, epoch))``
  抽取并以相同方式打乱，因此相同的 seed/epoch/num_workers 复现完全相同的流。
- 验证/测试窗口是**确定性的**：``num_windows`` 个均匀间隔的起点（不涉及 RNG），
  因此指标可精确复现。
"""

from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from .fasta import FastaRecord, read_region
from .tokenizer import DNATokenizer, N_ID, PAD_ID

# ---------------------------------------------------------------------------
# Contig 名称归一化
# ---------------------------------------------------------------------------

import re

_CHR_PREFIX_RE = re.compile(r"^chr([0-9]+|[XYM])$", re.IGNORECASE)
_NUM_ONLY_RE = re.compile(r"^([0-9]+)$")


def normalize_contig_name(raw: str) -> Tuple[str, str, bool]:
    """归一化 FASTA header 名称。

    返回 ``(normalized_name, kind, canonical)``，其中 kind 为
    ``"autosome" | "sex" | "mito" | "other"`` 之一，``canonical`` 表示该
    contig 属于规范核基因组（autosome + chrX/chrY）。

    处理 ``chr1``、``1``、``chrX``、``X``、``MT``、``chrM`` 等；
    任何无法映射的名称保留其原始名称，kind 为 ``"other"``。
    """
    name = raw.split()[0].strip()
    m = _CHR_PREFIX_RE.match(name)
    if m:
        c = m.group(1).upper()
        if c in ("X", "Y"):
            return f"chr{c}", "sex", True
        if c == "M":
            return "chrM", "mito", False
        return f"chr{int(c)}", "autosome", True
    m = _NUM_ONLY_RE.match(name)
    if m:
        n = int(m.group(1))
        if 1 <= n <= 22:
            return f"chr{n}", "autosome", True
        return f"chr{n}", "other", False
    u = name.upper()
    if u in ("X", "Y"):
        return f"chr{u}", "sex", True
    if u in ("M", "MT"):
        return "chrM", "mito", False
    return name, "other", False


# ---------------------------------------------------------------------------
# 划分方案
# ---------------------------------------------------------------------------


@dataclass
class ContigInfo:
    file: str
    raw_name: str
    name: str                    # 归一化名称（例如 "chr1"）
    kind: str                    # autosome | sex | mito | other
    canonical: bool
    length: int
    counts: Mapping[str, int]
    truncated: bool = False
    header: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "file": self.file,
            "raw_name": self.raw_name,
            "name": self.name,
            "kind": self.kind,
            "canonical": self.canonical,
            "length": self.length,
            "counts": dict(self.counts),
            "truncated": self.truncated,
            "header": self.header,
        }


@dataclass
class SplitConfig:
    """确定性的划分与窗口配置。"""

    val_contigs: Tuple[str, ...] = ("chr21",)
    test_contigs: Tuple[str, ...] = ("chr22",)
    exclude_contigs: Tuple[str, ...] = ("chrM",)
    include_sex_in_train: bool = True
    context_length: int = 512
    max_train_bases: Optional[int] = 10_000_000
    max_val_bases: Optional[int] = 1_000_000
    max_test_bases: Optional[int] = 1_000_000
    seed: int = 42
    chunk_size: int = 1 << 20
    ignore_n_in_loss: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "val_contigs": list(self.val_contigs),
            "test_contigs": list(self.test_contigs),
            "exclude_contigs": list(self.exclude_contigs),
            "include_sex_in_train": self.include_sex_in_train,
            "context_length": self.context_length,
            "max_train_bases": self.max_train_bases,
            "max_val_bases": self.max_val_bases,
            "max_test_bases": self.max_test_bases,
            "seed": self.seed,
            "chunk_size": self.chunk_size,
            "ignore_n_in_loss": self.ignore_n_in_loss,
        }


def build_split_plan(
    contigs: Sequence[ContigInfo],
    config: SplitConfig,
) -> Dict[str, List[ContigInfo]]:
    """将每个 contig 分配至 train / val / test / excluded（确定性）。

    未在 ``val_contigs`` / ``test_contigs`` / ``exclude_contigs`` 中
    指定的规范 contig 归入 train。非规范 contig 会被排除。
    若请求的 val/test contig 在数据中缺失，则确定性地将剩余最大的
    规范 contig（按长度，长度相同则按名称）作为回退分配，
    并将该回退记录在返回字典的 ``"notes"`` 键下
    （不属于划分列表）。
    """
    plan: Dict[str, List[ContigInfo]] = {
        "train": [],
        "val": [],
        "test": [],
        "excluded": [],
    }
    val_set = set(config.val_contigs)
    test_set = set(config.test_contigs)
    exclude_set = set(config.exclude_contigs)

    for c in contigs:
        if c.name in exclude_set:
            plan["excluded"].append(c)
        elif c.name in val_set:
            plan["val"].append(c)
        elif c.name in test_set:
            plan["test"].append(c)
        elif c.canonical and (config.include_sex_in_train or c.kind == "autosome"):
            plan["train"].append(c)
        else:
            plan["excluded"].append(c)

    notes: List[str] = []
    # 当请求的划分 contig 在数据中缺失时的确定性回退：
    # 分配剩余最大的规范 contig（长度相同则按名称），将其从 train 池中
    # 取出，并记录该回退。
    taken: set = set()

    def _fallback_candidate() -> Optional[ContigInfo]:
        candidates = [
            c
            for c in contigs
            if c.canonical
            and c.name not in exclude_set
            and c.name not in val_set
            and c.name not in test_set
            and c.name not in taken
        ]
        candidates.sort(key=lambda c: (-c.length, c.name))
        return candidates[0] if candidates else None

    if not plan["val"] and config.val_contigs:
        chosen = _fallback_candidate()
        if chosen is not None:
            taken.add(chosen.name)
            plan["val"].append(chosen)
            plan["train"] = [c for c in plan["train"] if c.name != chosen.name]
            notes.append(
                f"fallback: requested validation contig(s) "
                f"{list(config.val_contigs)} not found; assigned "
                f"{chosen.name} instead"
            )
    if not plan["test"] and config.test_contigs:
        chosen = _fallback_candidate()
        if chosen is not None:
            taken.add(chosen.name)
            plan["test"].append(chosen)
            plan["train"] = [c for c in plan["train"] if c.name != chosen.name]
            notes.append(
                f"fallback: requested test contig(s) {list(config.test_contigs)} "
                f"not found; assigned {chosen.name} instead"
            )
    plan["notes"] = notes
    return plan


def contig_infos_from_records(
    file: str, records: Sequence[FastaRecord]
) -> List[ContigInfo]:
    """从解析后的 records 构建归一化的 :class:`ContigInfo` 对象。"""
    out = []
    for r in records:
        name, kind, canonical = normalize_contig_name(r.name)
        out.append(
            ContigInfo(
                file=file,
                raw_name=r.name,
                name=name,
                kind=kind,
                canonical=canonical,
                length=r.seq_length,
                counts=dict(r.counts),
                truncated=r.truncated,
                header=r.header,
            )
        )
    return out


# ---------------------------------------------------------------------------
# 窗口几何
# ---------------------------------------------------------------------------


def make_deterministic_window_starts(
    contig_length: int, context_length: int, num_windows: int
) -> List[int]:
    """``num_windows`` 个均匀间隔的有效窗口起点（确定性）。

    起点 ``s`` 有效当且仅当 ``s + context_length + 1 <= contig_length``。
    最后一个有效起点是 ``contig_length - context_length - 1``；间隔为
    线性，因此第一个窗口从 0 开始且窗口覆盖整个 contig。
    """
    ctx = context_length
    if contig_length < ctx + 1 or num_windows <= 0:
        return []
    last = contig_length - (ctx + 1)
    n = min(num_windows, last + 1)
    if n == 1:
        return [0]
    step = last / (n - 1)
    return [int(round(i * step)) for i in range(n)]


def make_train_windows(
    contigs: Sequence[ContigInfo],
    context_length: int,
    max_bases: Optional[int],
    seed: int,
    epoch: int = 0,
) -> List[Tuple[str, int]]:
    """带种子、可复现的 ``(contig_name, start)`` 训练窗口列表。

    起点用 ``random.Random((seed, epoch))`` 在有效起点空间上均匀抽取
    （按 contig 长度加权），然后用同一 RNG 打乱该列表。窗口总数
    被限制为 ``(context_length + 1) * n_windows <= max_bases``；当
    ``max_bases=None`` 时，使用每个 train contig 的所有有效
    窗口。
    """
    if max_bases is not None:
        n_windows = max(0, max_bases // (context_length + 1))
    else:
        n_windows = None
    # 确定性整数键（自 Python 3.9 起弃用元组种子）：
    # 对固定的 (seed, epoch) 在不同 Python 版本间稳定。
    rng_key = (int(seed) * 2_654_435_761 + int(epoch) * 40_503 + 0x9E37_79B9) & 0xFFFF_FFFF
    rng = random.Random(rng_key)

    # 每个 contig 有效起点空间上的加权区间。
    # 起点 s 有效当且仅当 s + context_length + 1 <= length，因此 contig c
    # 贡献 (length - context_length) 个有效起点。
    starts: List[Tuple[str, int, int]] = []  # (name, valid_span, cum_end)
    total = 0
    for c in contigs:
        if c.length >= context_length + 1:
            span = c.length - context_length
            total += span
            starts.append((c.name, span, total))
    n = total if n_windows is None else min(n_windows, total)
    out = _sample_valid_starts(starts, total, n, rng)
    rng.shuffle(out)
    return out


def _sample_valid_starts(
    starts: List[Tuple[str, int, int]],  # (contig_name, valid_span, cum_end)
    total: int,
    n: int,
    rng: random.Random,
) -> List[Tuple[str, int]]:
    """在有效起点空间上均匀抽取 *n* 个 (contig, start) 对。"""
    cum_ends = [s[2] for s in starts]
    out: List[Tuple[str, int]] = []
    for _ in range(n):
        r = rng.randrange(total)
        idx = bisect.bisect_right(cum_ends, r)
        if idx >= len(starts):
            idx = len(starts) - 1
        name, span, _cum = starts[idx]
        out.append((name, rng.randrange(span)))
    return out


# ---------------------------------------------------------------------------
# PyTorch 窗口数据集
# ---------------------------------------------------------------------------


class DNAWindowDataset(torch.utils.data.Dataset):
    """从 FASTA 文件读取 ``context_length + 1`` 个碱基的窗口。

    ``mode="train"``：窗口随机但可通过 ``(seed, epoch)`` 复现。
    ``mode="eval"``：窗口是确定性的（均匀间隔）。
    没有窗口跨越 contig 边界。
    ``__getitem__`` 返回形状为 ``[context_length]`` 的
    ``(input_ids, target_ids)`` LongTensor，且 ``target == input`` 偏移一个碱基。
    """

    def __init__(
        self,
        mode: str,
        contigs: Sequence[ContigInfo],
        config: SplitConfig,
        index_by_file: Mapping[str, Mapping[str, FastaRecord]],
        epoch: int = 0,
        encode_stats: Optional[Dict[str, int]] = None,
    ) -> None:
        if mode not in ("train", "eval"):
            raise ValueError(f"mode must be 'train' or 'eval', got {mode!r}")
        self.mode = mode
        self.contigs = list(contigs)
        self.config = config
        self.index_by_file = index_by_file
        self.epoch = epoch
        self.tokenizer = DNATokenizer()
        self.encode_stats = encode_stats
        self._eval_split = "val"  # eval 窗口适用哪个上限
        self._lazy_train = self.mode == "train" and config.max_train_bases is None
        self._lazy_entries: List[Tuple[ContigInfo, int]] = []
        self._lazy_cumulative: List[int] = []
        self._lazy_total_starts = 0
        self._lazy_length = 0
        self._perm_a = 1
        self._perm_b = 0
        if self._lazy_train:
            total_bases = 0
            for c in self.contigs:
                span = max(0, c.length - config.context_length)
                if span:
                    self._lazy_total_starts += span
                    self._lazy_entries.append((c, span))
                    self._lazy_cumulative.append(self._lazy_total_starts)
                    total_bases += c.length
            # 一次有效的基因组遍历：每个可用碱基约生成一个不重叠的
            # context+1 样本，惰性生成。
            self._lazy_length = total_bases // (config.context_length + 1)
            self._set_lazy_permutation()
        self.windows: List[Tuple[str, str, int]] = self._build_windows()

    # -- 构造 -------------------------------------------------------
    def _set_lazy_permutation(self) -> None:
        """在所有有效起点上选择一个特定于 epoch 的双射。"""
        total = self._lazy_total_starts
        if total <= 1:
            self._perm_a, self._perm_b = 1, 0
            return
        rng = random.Random((self.config.seed * 2_654_435_761 + self.epoch * 40_503) & 0xFFFF_FFFF)
        a = rng.randrange(1, total)
        while math.gcd(a, total) != 1:
            a = (a + 1) % total or 1
        self._perm_a, self._perm_b = a, rng.randrange(total)

    def _lazy_window_at(self, idx: int) -> Tuple[str, str, int]:
        if idx < 0:
            idx += self._lazy_length
        if idx < 0 or idx >= self._lazy_length:
            raise IndexError(idx)
        flat = (self._perm_a * idx + self._perm_b) % self._lazy_total_starts
        ci = bisect.bisect_right(self._lazy_cumulative, flat)
        previous = self._lazy_cumulative[ci - 1] if ci else 0
        contig, _span = self._lazy_entries[ci]
        return contig.file, contig.name, flat - previous

    def _build_windows(self) -> List[Tuple[str, str, int]]:
        """返回该 mode/epoch 的 [(file, contig_name, start), ...]。"""
        cfg = self.config
        if self.mode == "train":
            if self._lazy_train:
                return []
            max_bases = cfg.max_train_bases
            starts = make_train_windows(
                self.contigs, cfg.context_length, max_bases, cfg.seed, self.epoch
            )
            by_name = {c.name: c for c in self.contigs}
            return [
                (by_name[name].file, name, start) for name, start in starts
            ]
        # eval：确定性窗口，分布在划分的 contig 上。
        ctx = cfg.context_length
        if self._eval_split == "val":
            max_bases = cfg.max_val_bases
        elif self._eval_split == "test":
            max_bases = cfg.max_test_bases
        else:  # pragma: no cover - 防御性
            raise ValueError(f"unknown eval split {self._eval_split!r}")
        if max_bases is None:
            total_windows = sum(
                max(0, c.length - ctx) for c in self.contigs
            )
        else:
            total_windows = max(0, max_bases // (ctx + 1))
        windows: List[Tuple[str, str, int]] = []
        for c in self.contigs:
            n_here = max(0, total_windows - len(windows))
            if n_here == 0:
                break
            for start in make_deterministic_window_starts(
                c.length, ctx, n_here
            ):
                windows.append((c.file, c.name, start))
        return windows

    def set_eval_split(self, split: str) -> "DNAWindowDataset":
        """选择 eval 窗口适用哪个上限（'val' 或 'test'）。"""
        self._eval_split = split
        self.windows = self._build_windows()
        return self

    def set_epoch(self, epoch: int) -> "DNAWindowDataset":
        """设置采样 epoch，并在 train 模式下重建窗口列表。

        train 窗口是 ``(seed, epoch)`` 的确定性纯函数
        （见 :func:`make_train_windows`），因此恢复的训练器会重建
        未中断运行本会使用的完全相同的窗口流。eval 窗口与 epoch 无关，
        因此那里无需重建。
        """
        epoch = int(epoch)
        if epoch == self.epoch and (self.windows or self._lazy_train):
            return self
        self.epoch = epoch
        if self.mode == "train":
            if self._lazy_train:
                self._set_lazy_permutation()
            else:
                self.windows = self._build_windows()
        return self

    # -- Dataset 接口 --------------------------------------------------
    def __len__(self) -> int:
        return self._lazy_length if self._lazy_train else len(self.windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        file, name, start = self._lazy_window_at(idx) if self._lazy_train else self.windows[idx]
        cfg = self.config
        seq = read_region(
            file,
            name,
            start,
            start + cfg.context_length + 1,
            index=self.index_by_file.get(file),
            chunk_size=cfg.chunk_size,
        )
        if len(seq) != cfg.context_length + 1:
            raise RuntimeError(
                f"window {name}[{start}:{start + cfg.context_length + 1}) "
                f"yielded {len(seq)} bases (expected {cfg.context_length + 1})"
            )
        ids = self.tokenizer.encode(seq, stats=self.encode_stats)
        input_ids = torch.tensor(ids[: cfg.context_length], dtype=torch.long)
        target_ids = torch.tensor(ids[1 : cfg.context_length + 1], dtype=torch.long)
        if cfg.ignore_n_in_loss:
            # N（“未知碱基”）目标是不可预测的噪声；通过改写为 PAD 将其
            # 从 loss/metrics 中屏蔽（train/eval 的 valid_mask 排除 pad
            # 位置，因此它们既不贡献 loss 也不贡献 accuracy）。输入中的 N
            # 保留在上下文中——模型仍能看到它们。
            target_ids = target_ids.masked_fill(
                target_ids == N_ID, PAD_ID
            )
        return input_ids, target_ids

    # -- 辅助函数 ------------------------------------------------------------
    def encode_stats_dict(self) -> Dict[str, int]:
        """返回适合 ``encode_stats=`` 的新 stats 字典。"""
        return {"ambiguous": 0, "other": 0}


def collate_stack(
    batch: Sequence[Tuple[torch.Tensor, torch.Tensor]]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """将定长窗口整理为堆叠的 ``[B, context_length]``。"""
    inputs, targets = zip(*batch)
    return torch.stack(inputs), torch.stack(targets)


def build_datasets(
    file_records: Mapping[str, Sequence[FastaRecord]],
    config: SplitConfig,
) -> Dict[str, object]:
    """从解析后的 records 构建 train/val/test 数据集及划分方案。

    Args:
        file_records: ``{file_path: [FastaRecord, ...]}``（每个文件一次流式
            扫描，例如来自 :func:`dna_lm.fasta.iter_fasta_records`）。
        config: 划分与窗口配置。
    """
    index_by_file = {
        f: {r.name: r for r in records} for f, records in file_records.items()
    }
    all_contigs: List[ContigInfo] = []
    for file, records in file_records.items():
        all_contigs.extend(contig_infos_from_records(file, records))
    plan = build_split_plan(all_contigs, config)

    train_ds = DNAWindowDataset("train", plan["train"], config, index_by_file)
    val_ds = DNAWindowDataset("eval", plan["val"], config, index_by_file).set_eval_split("val")
    test_ds = DNAWindowDataset("eval", plan["test"], config, index_by_file).set_eval_split("test")
    return {
        "train": train_ds,
        "val": val_ds,
        "test": test_ds,
        "plan": plan,
        "index_by_file": index_by_file,
    }


__all__ = [
    "normalize_contig_name",
    "ContigInfo",
    "SplitConfig",
    "build_split_plan",
    "contig_infos_from_records",
    "make_deterministic_window_starts",
    "make_train_windows",
    "DNAWindowDataset",
    "collate_stack",
    "build_datasets",
]

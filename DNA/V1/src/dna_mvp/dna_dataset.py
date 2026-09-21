"""用于因果 next-base 训练的流式 T2T DNA 窗口数据集。

窗口绝不跨越 contig 边界，且划分按 contig 定义，
因此任何窗口都不会在 train/validation/test 之间共享。窗口选择是
按固定 stride 进行的确定性枚举（不做随机重分配）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from .dna_lm import BASE_TO_ID, encode_bases
from .genome_manifest import stream_contig_sequence


@dataclass(frozen=True)
class WindowConfig:
    window: int = 2048
    stride: int = 2048
    max_bases_per_contig: Optional[int] = None
    max_total_bases: Optional[int] = None
    only_acgt: bool = True

    def __post_init__(self) -> None:
        if self.window < 2:
            raise ValueError("window must be >= 2")
        if self.stride < 1:
            raise ValueError("stride must be >= 1")
        if self.max_bases_per_contig is not None and self.max_bases_per_contig < self.window + 1:
            raise ValueError("max_bases_per_contig must exceed window")


def load_split_sequences(fasta: str, contig_names: Sequence[str], *,
                         max_bases_per_contig: Optional[int] = None,
                         max_total_bases: Optional[int] = None,
                         sanitize: bool = True) -> Tuple[Dict[str, str], dict]:
    """为请求的 contigs 加载有长度上限的大写序列。"""
    sequences: Dict[str, str] = {}
    total = 0
    for name in contig_names:
        if max_total_bases is not None and total >= int(max_total_bases):
            break
        per_contig = max_bases_per_contig
        if max_total_bases is not None:
            remain = int(max_total_bases) - total
            per_contig = remain if per_contig is None else min(per_contig, remain)
        seq = stream_contig_sequence(fasta, name, max_bases=per_contig)
        if sanitize:
            seq = "".join(ch if ch in "ACGT" else "N" for ch in seq)
        if seq:
            sequences[name] = seq
            total += len(seq)
    stats = {"contigs": list(sequences), "total_bases": total,
             "per_contig_bases": {k: len(v) for k, v in sequences.items()}}
    return sequences, stats


def window_starts(length: int, window: int, stride: int) -> List[int]:
    """单个 contig 上确定性的、不跨越边界的窗口起点。"""
    if length < window + 1:
        return []
    last = length - (window + 1)
    return list(range(0, last + 1, stride))


class DNAWindowDataset(Dataset):
    """将数据集索引映射为长度为 window 的 (input_ids, labels)。"""

    def __init__(self, sequences: Dict[str, str], window: int = 2048, stride: int = 2048):
        if window < 2:
            raise ValueError("window must be >= 2")
        self.window = int(window)
        self.stride = int(stride)
        self.contigs: List[str] = list(sequences)
        self.arrays: Dict[str, torch.Tensor] = {}
        self.index: List[Tuple[str, int]] = []
        for name in self.contigs:
            seq = sequences[name]
            ids = torch.tensor(encode_bases(seq), dtype=torch.long)
            self.arrays[name] = ids
            for start in window_starts(len(seq), self.window, self.stride):
                self.index.append((name, start))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        name, start = self.index[idx]
        ids = self.arrays[name][start:start + self.window + 1]
        return ids[:-1].clone(), ids[1:].clone()

    def stats(self) -> dict:
        return {"window": self.window, "stride": self.stride, "contigs": self.contigs,
                "windows": len(self.index),
                "per_contig_windows": {name: sum(1 for n, _ in self.index if n == name)
                                       for name in self.contigs}}


def make_window_dataset(sequences: Dict[str, str], config: WindowConfig) -> DNAWindowDataset:
    return DNAWindowDataset(sequences, window=config.window, stride=config.stride)


__all__ = ["WindowConfig", "load_split_sequences", "window_starts",
           "DNAWindowDataset", "make_window_dataset"]

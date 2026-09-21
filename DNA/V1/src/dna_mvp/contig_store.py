"""单遍 T2T contig token 存储与内存映射窗口数据集。

早期的流式加载器会为每个请求的 contig 重新扫描 3 GB 的 FASTA，
并将整个 contig 作为 Python 字符串保存，无法扩展到完整训练。
本模块一次性将组装转换为按 contig 划分的 uint8 token 文件
（A=0、C=1、G=2、T=3、other=4），并从内存映射训练，因此全规模运行
每个样本只占用 O(window) 内存，且对源文件仅扫描一遍。
"""
from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .genome_manifest import DEFAULT_VAL, DEFAULT_TEST, DEFAULT_EXCLUDE, assign_splits

STORE_VERSION = 1
IGNORE_INDEX = -100


def _make_code_table() -> bytes:
    table = bytearray([4] * 256)
    for byte, code in ((ord("A"), 0), (ord("a"), 0), (ord("C"), 1), (ord("c"), 1),
                       (ord("G"), 2), (ord("g"), 2), (ord("T"), 3), (ord("t"), 3)):
        table[byte] = code
    return bytes(table)


CODE_TABLE = _make_code_table()
CODE_TO_ID = np.array([4, 5, 6, 7, 3], dtype=np.int64)  # A C G T other -> 词表 id
TEXT_TABLE = bytes([65, 67, 71, 84, 78] + [78] * 251)  # 编码 0..4 -> A C G T N


def codes_to_text(codes) -> str:
    return np.asarray(codes, dtype=np.uint8).tobytes().translate(TEXT_TABLE).decode("ascii")


def build_contig_store(fasta: str | Path, out_dir: str | Path, *,
                       val_names: Sequence[str] = DEFAULT_VAL,
                       test_names: Sequence[str] = DEFAULT_TEST,
                       exclude_names: Sequence[str] = DEFAULT_EXCLUDE,
                       chunk_size: int = 1 << 20) -> dict:
    """在单次读取遍历中将一个 FASTA 转换为按 contig 划分的 token 文件。"""
    source = Path(fasta)
    if not source.is_file():
        raise FileNotFoundError(source)
    root = Path(out_dir)
    contig_dir = root / "contigs"
    contig_dir.mkdir(parents=True, exist_ok=True)
    records: Dict[str, dict] = {}
    order: List[str] = []
    current: Optional[str] = None
    handle = None
    buffer: List[bytes] = []

    def flush() -> None:
        if buffer and handle is not None:
            handle.write(b"".join(buffer))
            buffer.clear()

    def open_contig(name: str) -> None:
        nonlocal handle, current
        flush()
        if handle is not None:
            handle.close()
        path = contig_dir / (name + ".bin")
        handle = path.open("wb")
        current = name
        if name not in records:
            records[name] = {"name": name, "file": str(path.relative_to(root)), "length": 0}
            order.append(name)

    with source.open("rb") as src:
        pending = b""
        while True:
            raw = src.read(chunk_size)
            if not raw:
                break
            data = pending + raw
            lines = data.split(b"\n")
            pending = lines.pop() if not data.endswith(b"\n") else b""
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(b">"):
                    name = line[1:].split(None, 1)[0].decode("ascii", "replace") if len(line) > 1 else ""
                    if not name:
                        raise ValueError("FASTA header has no name")
                    open_contig(name)
                else:
                    if handle is None:
                        raise ValueError("sequence before first FASTA header")
                    encoded = line.translate(CODE_TABLE)
                    buffer.append(encoded)
                    records[current]["length"] += len(encoded)
                    if len(buffer) >= 128:
                        flush()
            if pending and not pending.startswith(b">"):
                if handle is None:
                    raise ValueError("sequence before first FASTA header")
                encoded = pending.translate(CODE_TABLE)
                buffer.append(encoded)
                records[current]["length"] += len(encoded)
                pending = b""
        if pending:
            text = pending.strip()
            if text and not text.startswith(b">"):
                encoded = text.translate(CODE_TABLE)
                buffer.append(encoded)
                records[current]["length"] += len(encoded)
        flush()
        if handle is not None:
            handle.close()

    rec_list = [{"raw_name": name, "length": records[name]["length"]} for name in order]
    splits = assign_splits(rec_list, val_names=val_names, test_names=test_names,
                           exclude_names=exclude_names)
    for name in order:
        if name in splits["val"]:
            records[name]["split"] = "val"
        elif name in splits["test"]:
            records[name]["split"] = "test"
        elif name in splits["excluded"]:
            records[name]["split"] = "excluded"
        else:
            records[name]["split"] = "train"
    manifest = {"store_version": STORE_VERSION, "fasta": str(source),
                "code_table": {"A": 0, "C": 1, "G": 2, "T": 3, "other": 4},
                "contigs": records, "splits": splits,
                "total_bases": int(sum(records[n]["length"] for n in order))}
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


class ContigStore:
    """contig token 存储的只读视图。"""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.contigs: Dict[str, dict] = self.manifest["contigs"]

    def split_names(self, split: str) -> List[str]:
        return [n for n in self.manifest["splits"].get(split, []) if n in self.contigs]

    def open(self, name: str) -> np.memmap:
        return np.memmap(self.root / self.contigs[name]["file"], dtype=np.uint8, mode="r")

    def length(self, name: str) -> int:
        return int(self.contigs[name]["length"])

    def total_bases(self, split: str) -> int:
        return sum(self.length(n) for n in self.split_names(split))


class MemmapWindowDataset(Dataset):
    """从内存映射提供的 next-base 窗口，一次一个 contig。"""

    def __init__(self, store: ContigStore, split: str = "train", *, window: int = 2048,
                 stride: Optional[int] = None, ignore_unk: bool = True):
        if window < 2:
            raise ValueError("window must be >= 2")
        self.store = store
        self.window = int(window)
        self.stride = int(stride or window)
        self.ignore_unk = bool(ignore_unk)
        self.contigs = store.split_names(split)
        if not self.contigs:
            raise ValueError("no contigs for split: " + str(split))
        self.arrays = {name: store.open(name) for name in self.contigs}
        self.counts = [max(0, (len(self.arrays[n]) - self.window - 1) // self.stride + 1)
                       for n in self.contigs]
        self.cum = np.cumsum([0] + self.counts)
        self.total = int(self.cum[-1])

    def __len__(self) -> int:
        return self.total

    def stats(self) -> dict:
        return {"window": self.window, "stride": self.stride, "contigs": len(self.contigs),
                "windows": self.total,
                "per_contig_windows": dict(zip(self.contigs, self.counts))}

    def __getitem__(self, idx: int):
        if idx < 0:
            idx += self.total
        if not 0 <= idx < self.total:
            raise IndexError(idx)
        ci = int(bisect_right(self.cum, idx) - 1)
        name = self.contigs[ci]
        start = int((idx - self.cum[ci]) * self.stride)
        raw = np.asarray(self.arrays[name][start:start + self.window + 1], dtype=np.uint8)
        ids = CODE_TO_ID[np.clip(raw, 0, 4)]
        inputs = ids[:-1].astype(np.int64)
        labels = ids[1:].astype(np.int64)
        if self.ignore_unk:
            labels = labels.copy()
            labels[raw[1:] == 4] = IGNORE_INDEX
        return torch.from_numpy(inputs), torch.from_numpy(labels)


__all__ = ["STORE_VERSION", "IGNORE_INDEX", "CODE_TABLE", "CODE_TO_ID", "TEXT_TABLE",
           "codes_to_text", "build_contig_store", "ContigStore", "MemmapWindowDataset"]

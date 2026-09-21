"""流式 T2T-CHM13 contig 扫描、manifest 与确定性划分。

仅使用有界读取；从不在内存中完整加载 3 GB 的 FASTA。划分
按 contig 粒度分配（chr21 为 validation、chr22 为 test、chrM 排除、
其余为 train），因此来自同一 contig 的窗口绝不会泄漏到不同集合。
可选的按 contig 碱基数上限可让 smoke/development manifest 保持廉价。
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

DEFAULT_VAL = ("chr21",)
DEFAULT_TEST = ("chr22",)
DEFAULT_EXCLUDE = ("chrM", "MT")
SCHEMA_VERSION = 1


def _open(path: Path):
    return gzip.open(path, "rb") if path.name.lower().endswith(".gz") else path.open("rb")


def _base_counts(text: str) -> Dict[str, int]:
    counts = {b: 0 for b in "ACGTN"}
    other = 0
    for ch in text:
        if ch in counts:
            counts[ch] += 1
        else:
            other += 1
    counts["other"] = other
    return counts


def iter_contig_records(path: str | Path, chunk_size: int = 1 << 20,
                        max_bases_per_contig: Optional[int] = None) -> Iterator[dict]:
    """在一次有界内存遍历中产出各 contig 的元数据。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    p = Path(path)
    name: Optional[str] = None
    header = ""
    length = 0
    counts = {b: 0 for b in "ACGTN"}
    other = 0
    truncated = False
    buffer = ""

    def finish() -> dict:
        return {"raw_name": name, "header": header, "length": length,
                "counts": dict(counts, other=other), "truncated": truncated}

    def add(text: str) -> None:
        nonlocal length, other, truncated
        if truncated or not text:
            return
        if max_bases_per_contig is not None:
            remain = int(max_bases_per_contig) - length
            if remain <= 0:
                truncated = True
                return
            if len(text) > remain:
                text = text[:remain]
                truncated = True
        for ch in text:
            if ch in counts:
                counts[ch] += 1
            else:
                other += 1
        length += len(text)

    with _open(p) as fh:
        while True:
            raw = fh.read(chunk_size)
            if not raw:
                break
            text = buffer + raw.decode("ascii", errors="replace")
            buffer = ""
            lines = text.split("\n")
            if text and not text.endswith("\n"):
                buffer = lines.pop()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if name is not None:
                        yield finish()
                    header = line[1:].strip()
                    name = header.split(None, 1)[0] if header else ""
                    length = 0
                    counts = {b: 0 for b in "ACGTN"}
                    other = 0
                    truncated = False
                elif name is not None:
                    add(line.upper())
        if buffer.strip():
            line = buffer.strip()
            if line.startswith(">"):
                if name is not None:
                    yield finish()
                header = line[1:].strip()
                name = header.split(None, 1)[0] if header else ""
                length = 0
            else:
                add(line.upper())
    if name is not None:
        yield finish()


def assign_splits(records: Sequence[dict], val_names: Sequence[str] = DEFAULT_VAL,
                  test_names: Sequence[str] = DEFAULT_TEST,
                  exclude_names: Sequence[str] = DEFAULT_EXCLUDE) -> Dict[str, List[str]]:
    """确定性的 contig 级划分；任何 contig 都不会出现在两个集合中。"""
    val, test, exclude = set(val_names), set(test_names), set(exclude_names)
    out = {"train": [], "val": [], "test": [], "excluded": []}
    seen = set()
    for rec in records:
        name = rec["raw_name"]
        if name in seen:
            raise ValueError("duplicate contig name: " + str(name))
        seen.add(name)
        if name in val:
            out["val"].append(name)
        elif name in test:
            out["test"].append(name)
        elif name in exclude:
            out["excluded"].append(name)
        else:
            out["train"].append(name)
    return out


def build_manifest(path: str | Path, *, max_bases_per_contig: Optional[int] = None,
                   chunk_size: int = 1 << 20, val_names: Sequence[str] = DEFAULT_VAL,
                   test_names: Sequence[str] = DEFAULT_TEST,
                   exclude_names: Sequence[str] = DEFAULT_EXCLUDE,
                   note: str = "") -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    records = list(iter_contig_records(p, chunk_size=chunk_size,
                                       max_bases_per_contig=max_bases_per_contig))
    splits = assign_splits(records, val_names, test_names, exclude_names)
    for rec in records:
        if rec["raw_name"] in splits["val"]:
            rec["split"] = "val"
        elif rec["raw_name"] in splits["test"]:
            rec["split"] = "test"
        elif rec["raw_name"] in splits["excluded"]:
            rec["split"] = "excluded"
        else:
            rec["split"] = "train"
    return {"schema_version": SCHEMA_VERSION, "fasta": str(p),
            "fasta_size_bytes": p.stat().st_size,
            "max_bases_per_contig": max_bases_per_contig, "chunk_size": int(chunk_size),
            "splits": splits, "contigs": records,
            "total_scanned_bases": sum(r["length"] for r in records),
            "note": note}


def write_manifest(manifest: dict, output: str | Path) -> Path:
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return out


def load_manifest(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def manifest_contigs(manifest: dict, split: str) -> List[str]:
    return list(manifest["splits"].get(split, []))


def stream_contig_sequence(path: str | Path, contig: str, *,
                           max_bases: Optional[int] = None,
                           chunk_size: int = 1 << 20) -> str:
    """使用有界读取返回单个 contig 的大写序列。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    p = Path(path)
    target = None
    buffer = ""
    parts: List[str] = []
    total = 0
    with _open(p) as fh:
        while True:
            raw = fh.read(chunk_size)
            if not raw:
                break
            text = buffer + raw.decode("ascii", errors="replace")
            buffer = ""
            lines = text.split("\n")
            if text and not text.endswith("\n"):
                buffer = lines.pop()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if target is not None:
                        return "".join(parts)
                    name = line[1:].split(None, 1)[0] if len(line) > 1 else ""
                    if name == contig or name.lower() == contig.lower():
                        target = name
                elif target is not None:
                    seq = line.upper()
                    if max_bases is not None:
                        remain = int(max_bases) - total
                        if remain <= 0:
                            return "".join(parts)
                        seq = seq[:remain]
                    parts.append(seq)
                    total += len(seq)
                    if max_bases is not None and total >= int(max_bases):
                        return "".join(parts)
    if target is not None:
        return "".join(parts)
    raise KeyError("contig not found: " + str(contig))


__all__ = [
    "DEFAULT_VAL", "DEFAULT_TEST", "DEFAULT_EXCLUDE", "SCHEMA_VERSION",
    "iter_contig_records", "assign_splits", "build_manifest", "write_manifest",
    "load_manifest", "manifest_contigs", "stream_contig_sequence",
]

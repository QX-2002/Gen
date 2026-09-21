"""小型流式 FASTA manifest 与确定性划分工具。

仅使用固定大小的 ``read`` 调用；从不累积序列文本。
这些辅助函数独立于 ``dna_lm``，返回普通的 dataclasses/dicts，
便于序列化为 JSON。
"""
from __future__ import annotations
import gzip, hashlib, json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator, Sequence

FASTA_SUFFIXES = (".fa", ".fasta", ".fna", ".fa.gz", ".fasta.gz", ".fna.gz")

def is_fasta_path(path: str | Path) -> bool:
    return str(path).lower().endswith(FASTA_SUFFIXES)

def find_fasta_files(root: str | Path) -> list[Path]:
    p = Path(root)
    if not p.is_dir():
        raise FileNotFoundError(p)
    return sorted(x for x in p.rglob("*") if x.is_file() and is_fasta_path(x))

def _open(path: Path):
    return gzip.open(path, "rb") if path.name.lower().endswith(".gz") else path.open("rb")

@dataclass
class FastaRecord:
    file: str
    name: str
    header: str
    length: int = 0
    counts: dict[str, int] = field(default_factory=lambda: {"A":0,"C":0,"G":0,"T":0,"N":0,"other":0})
    truncated: bool = False
    def to_dict(self) -> dict:
        d = asdict(self)
        d["seq_length"] = d["length"]
        return d
    @property
    def seq_length(self) -> int:
        return self.length

def _add_sequence(rec: FastaRecord, text: str, limit_bases: int | None) -> None:
    if rec.truncated:
        return
    seq = "".join(text.split()).upper()
    if limit_bases is not None:
        remain = int(limit_bases) - rec.length
        if remain <= 0:
            rec.truncated = True
            return
        if len(seq) > remain:
            seq = seq[:remain]
            rec.truncated = True
    rec.counts["A"] += seq.count("A"); rec.counts["C"] += seq.count("C")
    rec.counts["G"] += seq.count("G"); rec.counts["T"] += seq.count("T")
    rec.counts["N"] += seq.count("N")
    rec.counts["other"] += len(seq) - sum(seq.count(x) for x in "ACGTN")
    rec.length += len(seq)


def iter_fasta_records(path: str | Path, chunk_size: int = 1 << 20,
                       limit_bases: int | None = None) -> Iterator[FastaRecord]:
    """在一次有界内存遍历中产出各记录的元数据。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    p = Path(path); current: FastaRecord | None = None; pending = ""
    with _open(p) as fh:
        while True:
            raw = fh.read(chunk_size)
            if not raw: break
            text = pending + raw.decode("ascii", errors="replace")
            pending = ""
            parts = text.splitlines(keepends=True)
            tail = ""
            if parts and not parts[-1].endswith(("\n", "\r")):
                tail = parts.pop()
            for line in parts:
                line = line.strip()
                if not line: continue
                if line.startswith(">"):
                    if current is not None: yield current
                    header = line[1:].strip()
                    name = header.split(None, 1)[0] if header else ""
                    if not name: raise ValueError("FASTA header has no name")
                    current = FastaRecord(str(p), name, header)
                else:
                    if current is None: raise ValueError("sequence before first FASTA header")
                    _add_sequence(current, line, limit_bases)
            # 不完整的 header 必须保留，但任意长的
            # 序列行可以立即按 chunk 安全地逐块统计。
            if tail.startswith(">"):
                pending = tail
            elif tail:
                if current is None: raise ValueError("sequence before first FASTA header")
                _add_sequence(current, tail, limit_bases)
    if pending.strip():
        header = pending.strip()[1:].strip(); name = header.split(None, 1)[0] if header else ""
        if not name: raise ValueError("FASTA header has no name")
        if current is not None: yield current
        current = FastaRecord(str(p), name, header)
    if current is not None: yield current

def split_records(records: Sequence[FastaRecord], *, val_names: Sequence[str] = ("chr21",),
                  test_names: Sequence[str] = ("chr22",), exclude_names: Sequence[str] = ("chrM", "MT"),
                  include_excluded: bool = False) -> dict[str, list[FastaRecord]]:
    """按规范化 contig 名称确定性地划分记录。"""
    val, test, excluded, train = set(val_names), set(test_names), set(exclude_names), []
    out = {"train": train, "val": [], "test": [], "excluded": []}
    for rec in records:
        if rec.name in val: out["val"].append(rec)
        elif rec.name in test: out["test"].append(rec)
        elif rec.name in excluded: out["excluded"].append(rec)
        else: train.append(rec)
    if not include_excluded: out["excluded"] = []
    return out

def build_manifest(root: str | Path, *, chunk_size: int = 1 << 20,
                   checksum: bool = False, val_names: Sequence[str] = ("chr21",),
                   test_names: Sequence[str] = ("chr22",), exclude_names: Sequence[str] = ("chrM", "MT")) -> dict:
    """扫描 FASTA 文件并返回可 JSON 序列化的 manifest。"""
    files = find_fasta_files(root); records = []
    file_info = {}
    for p in files:
        recs = list(iter_fasta_records(p, chunk_size=chunk_size)); records.extend(recs)
        st = p.stat(); info = {"size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "records": len(recs), "total_bases": sum(r.length for r in recs)}
        if checksum:
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""): h.update(block)
            info["sha256"] = h.hexdigest()
        file_info[str(p)] = info
    groups = split_records(records, val_names=val_names, test_names=test_names, exclude_names=exclude_names, include_excluded=True)
    return {"schema_version": 1, "root": str(Path(root)), "chunk_size": int(chunk_size),
            "files": file_info, "records": [r.to_dict() for r in records],
            "splits": {k: [r.name for r in v] for k, v in groups.items()}}

def write_manifest(root: str | Path, output: str | Path, **kwargs) -> dict:
    manifest = build_manifest(root, **kwargs); out = Path(output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"); return manifest

__all__ = ["FASTA_SUFFIXES", "FastaRecord", "is_fasta_path", "find_fasta_files", "iter_fasta_records", "split_records", "build_manifest", "write_manifest"]

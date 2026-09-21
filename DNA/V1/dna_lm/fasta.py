"""流式 FASTA 发现、解析、索引与区域访问。

设计说明
------------
- **不用 ``readline`` / 不无界 ``read``。**  文件始终以固定大小的二进制
  块（默认 1 MiB）消费并解码为文本。因此，即使整个序列
  是一整行 3 GB 的 FASTA 也能以 ``O(chunk_size)`` 内存处理：
  行结构无关紧要，因为序列文本就是 ``>`` header 行之间的
  所有内容，被增量处理。
- **流式扫描。**  :func:`iter_fasta_records` 对每个文件执行一次扫描，
  返回每个 record 的元数据（name、header、length、A/C/G/T/N/other
  计数、稀疏字节 marker）。序列本身从不保存在内存中。
- **有界随机访问。**  对于未压缩文件，:func:`read_region`
  使用稀疏 marker（每个 chunk 边界一个，锚定在 record 的
  第一个碱基），跳到接近请求的碱基偏移处；最坏情况下的
  重新扫描是几个 ``chunk_size`` 块，而不是整个 contig。
  gzip 流无法随机 seek，因此 gzip 文件的区域读取
  回退为顺序流式扫描（仍是常数内存）。
- **严格发现。**  仅识别 ``.fa`` / ``.fasta`` / ``.fna`` 及其
  ``.gz`` 形式。``.mmi``、``.fai``、``.txt`` 等从不
  被视为序列文件。
- **持久化 record/index 缓存。**  :func:`load_fasta_records_cached` 从
  ``artifacts/cache/fasta`` 下经过校验的 JSON 缓存中提供每个 record 的
  元数据（name、header、length、counts、稀疏字节 marker），
  而不是重新扫描多 GB 的 assembly。缓存以源路径为键
  （sha256），并针对 schema / parser version / path / size /
  mtime / chunk_size 进行校验；任何不匹配或损坏文件都会触发原子重建。
  缓存是生成的 artifacts，**从不**写入 ``dataset/`` 下。
"""

from __future__ import annotations

import bisect
import gzip
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 发现
# ---------------------------------------------------------------------------

FASTA_SUFFIXES: Tuple[str, ...] = (".fa", ".fasta", ".fna")
GZIP_SUFFIX: str = ".gz"

# 接受的严格文件后缀集合：共 6 种形式。
VALID_FASTA_SUFFIXES: Tuple[str, ...] = tuple(
    s + g for s in FASTA_SUFFIXES for g in ("", GZIP_SUFFIX)
)


def is_fasta_path(path: str | Path) -> bool:
    """仅当文件名以可接受的 FASTA 后缀结尾时才为 True。

    设计上严格：``hs1.fa.mmi``、``hs1.fa.fai``、``hs1.fa.txt`` 以及
    裸 ``.gz`` 文件都会被拒绝。
    """
    lower = str(path).lower()
    return lower.endswith(VALID_FASTA_SUFFIXES)


def find_fasta_files(root: str | Path) -> List[Path]:
    """递归发现 *root* 下的 FASTA 文件（已排序，严格后缀）。"""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"data root does not exist or is not a directory: {root}"
        )
    return sorted(
        p for p in root.rglob("*") if p.is_file() and is_fasta_path(p)
    )


def file_metadata(path: str | Path, checksum: bool = False) -> Dict[str, object]:
    """数据文件的大小 / mtime（以及可选的 sha256），用于 manifest。"""
    p = Path(path)
    st = p.stat()
    meta: Dict[str, object] = {
        "size_bytes": st.st_size,
        "mtime": st.st_mtime,
        "sha256": None,
    }
    if checksum:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            while True:
                block = fh.read(1 << 20)
                if not block:
                    break
                h.update(block)
        meta["sha256"] = h.hexdigest()
    return meta


# ---------------------------------------------------------------------------
# 底层流式解析器
# ---------------------------------------------------------------------------

MAX_HEADER_CHARS = 1 << 16  # 64 KiB；真实 FASTA header 只有几百字节


def _is_gzip_path(path: str | Path) -> bool:
    return str(path).lower().endswith(GZIP_SUFFIX)


def open_maybe_gzip(path: str | Path, mode: str = "rb"):
    """当文件名以 ``.gz`` 结尾时，透明地以 gzip 方式打开 *path*。"""
    if _is_gzip_path(path):
        return gzip.open(path, mode)
    return open(path, mode)


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("ascii")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace")


def _strip_ws(text: str) -> str:
    """从文本块中移除所有空白（普通行的快速路径）。"""
    if (
        "\n" not in text
        and "\r" not in text
        and " " not in text
        and "\t" not in text
    ):
        return text
    return "".join(text.split())


def _header_name(header: str) -> str:
    """Contig 名称 = header 中以空白分隔的第一个 token。"""
    return header.split()[0] if header else ""


def _scan_records(
    fh, chunk_size: int, start_byte: int = 0
) -> Iterator[Tuple[str, str, str, int, Optional[int]]]:
    """流式 FASTA 解析器核心。

    产生 5 元组 ``(kind, name, payload, chunk_start, extra)``：

    - ``("header", name, header_text, chunk_start, seq_start_byte)`` — 在
      每个 record 的开头；``seq_start_byte`` 是 header 行之后
      第一个字符的字节偏移（未压缩坐标）。
    - ``("seq", name, seq_chunk, chunk_start, None)`` — 去除空白后的
      序列块（不转大写；由调用方决定）。当 ``>`` 将一个读取块
      拆分时，多个块可能共享 ``chunk_start``。

    ``chunk_start`` 始终是产生该事件的读取块的字节偏移，
    因此使用方可以通过跨连续事件比较它
    来检测 chunk 边界。

    处理任意长的序列行：文件以固定大小的块读取，
    且从不物化整行。
    """
    if start_byte:
        fh.seek(start_byte)
    file_pos = start_byte
    header_buf: Optional[str] = None  # None 表示当前不在 header 内
    cur_name: Optional[str] = None

    while True:
        raw = fh.read(chunk_size)
        if not raw:
            break
        chunk_start = file_pos
        file_pos += len(raw)
        text = _decode(raw)
        i, n = 0, len(text)
        while i < n:
            if header_buf is not None:
                j = text.find("\n", i)
                if j == -1:
                    header_buf += text[i:]
                    if len(header_buf) > MAX_HEADER_CHARS:
                        raise ValueError(
                            f"header line longer than {MAX_HEADER_CHARS} chars "
                            f"(malformed FASTA) near byte {chunk_start + i}"
                        )
                    i = n
                else:
                    header_buf += text[i:j]
                    header = header_buf
                    header_buf = None
                    name = _header_name(header)
                    if not name:
                        raise ValueError(
                            f"empty contig name in header {header!r}"
                        )
                    cur_name = name
                    yield ("header", name, header, chunk_start, chunk_start + j + 1)
                    i = j + 1
            else:
                k = text.find(">", i)
                end = n if k == -1 else k
                if end > i:
                    seq = _strip_ws(text[i:end])
                    if seq:
                        if cur_name is None:
                            raise ValueError(
                                "sequence data before the first '>' header "
                                f"near byte {chunk_start + i}"
                            )
                        yield ("seq", cur_name, seq, chunk_start, None)
                if k != -1:
                    header_buf = ""
                    i = k + 1
                else:
                    i = n

    if header_buf is not None:
        # 末尾 header 行没有结尾换行符。
        header = header_buf
        name = _header_name(header)
        if name:
            yield ("header", name, header, file_pos, file_pos)


# ---------------------------------------------------------------------------
# Record 模型与流式扫描
# ---------------------------------------------------------------------------


@dataclass
class FastaRecord:
    """一次流式扫描产生的单个 FASTA record 的元数据。"""

    file: str
    name: str                       # header 的第一个 token
    header: str                     # 完整 header 文本（不含 '>'）
    seq_length: int = 0
    counts: Dict[str, int] = field(
        default_factory=lambda: {"A": 0, "C": 0, "G": 0, "T": 0, "N": 0, "other": 0}
    )
    # header 行之后第一个字符的字节偏移
    # （未压缩坐标；gzip 时为 None）。
    seq_start_byte: Optional[int] = None
    # 稀疏 marker [(base_offset, byte_offset), ...]，且 markers[0][0] == 0。
    # 仅在未压缩文件上可用于随机访问。
    markers: List[Tuple[int, int]] = field(default_factory=list)
    # 当计数被 limit_bases 提前停止时为 True。
    truncated: bool = False

    @property
    def total_bases(self) -> int:
        return self.seq_length

    # -- 序列化 ------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        """可 JSON 序列化的 dict（markers 变为 ``[base, byte]`` 对）。"""
        return {
            "file": self.file,
            "name": self.name,
            "header": self.header,
            "seq_length": self.seq_length,
            "counts": dict(self.counts),
            "seq_start_byte": self.seq_start_byte,
            "markers": [[a, b] for a, b in self.markers],
            "truncated": self.truncated,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object], *, file: Optional[str] = None) -> "FastaRecord":
        """从 :meth:`to_dict` 的输出重建 record（JSON 往返安全）。

        *file* 覆盖存储的源路径（调用方传入实际提供数据的
        路径）；对于 gzip 或无 marker 的 record，
        ``seq_start_byte`` / ``markers`` 保持为 ``None`` / 空。
        """
        counts = {k: int(v) for k, v in (d.get("counts") or {}).items()}
        for k in ("A", "C", "G", "T", "N", "other"):
            counts.setdefault(k, 0)
        markers = [(int(a), int(b)) for a, b in (d.get("markers") or [])]
        seq_start = d.get("seq_start_byte")
        return cls(
            file=str(file if file is not None else d.get("file", "")),
            name=str(d.get("name", "")),
            header=str(d.get("header", "")),
            seq_length=int(d.get("seq_length", 0)),
            counts=counts,
            seq_start_byte=None if seq_start is None else int(seq_start),
            markers=markers,
            truncated=bool(d.get("truncated", False)),
        )


def _count_into(rec: FastaRecord, seq: str, limit_bases: Optional[int]) -> None:
    """将大写归一化的块原地计数到 *rec* 中。"""
    if rec.truncated or not seq:
        return
    upper = seq if seq.isupper() else seq.upper()
    if limit_bases is not None:
        remaining = limit_bases - rec.seq_length
        if len(upper) > remaining:
            upper = upper[:remaining]
            rec.truncated = True
    n_a = upper.count("A")
    n_c = upper.count("C")
    n_g = upper.count("G")
    n_t = upper.count("T")
    n_n = upper.count("N")
    rec.counts["A"] += n_a
    rec.counts["C"] += n_c
    rec.counts["G"] += n_g
    rec.counts["T"] += n_t
    rec.counts["N"] += n_n
    rec.counts["other"] += len(upper) - (n_a + n_c + n_g + n_t + n_n)
    rec.seq_length += len(upper)


def iter_fasta_records(
    path: str | Path,
    chunk_size: int = 1 << 20,
    limit_bases: Optional[int] = None,
) -> Iterator[FastaRecord]:
    """流式处理一个 FASTA 文件，并为每个 record 产生一个 :class:`FastaRecord`。

    Args:
        path: FASTA 文件（可选 gzip 压缩）。
        chunk_size: 读取粒度（字节）；也是 marker 间距。
        limit_bases: 可选的每 record 计数上限，用于快速检查；
            超过它的 record 会被标记 ``truncated=True``。

    内存为 O(record 数量) 加 O(chunk_size)；序列本身
    从不存储。

    稀疏 marker（仅未压缩文件）放置于：

    - ``(0, seq_start_byte)`` 在 record 的第一个碱基（锚点），以及
    - ``(seq_length, chunk_start)`` 在每个严格落在
      record 序列区域内部的 chunk 边界。

    ``read_region`` 随后 seek 到最接近的 marker ``<= start``，因此
    最坏情况下的重新扫描是几个 ``chunk_size`` 块，而不是整个
    contig。边界位于序列区域内部当且仅当前一个 chunk
    以序列文本结尾（或紧接 header 结束之后），且
    下一个事件是序列事件——中间没有 ``>``。
    """
    path = Path(path)
    is_gz = _is_gzip_path(path)
    rec: Optional[FastaRecord] = None
    cur_byte: Optional[int] = None
    last_kind: Optional[str] = None  # 前一个 chunk 最后一个事件的 kind

    with open_maybe_gzip(path, "rb") as fh:
        for kind, name, payload, byte, extra in _scan_records(
            fh, chunk_size=chunk_size
        ):
            if cur_byte is not None and byte != cur_byte:
                # 恰在此事件之前发生了 chunk 边界。
                if (
                    kind == "seq"
                    and last_kind in ("seq", "header")
                    and rec is not None
                    and not rec.truncated
                    and not is_gz
                ):
                    if not rec.markers or rec.markers[-1][1] != byte:
                        rec.markers.append((rec.seq_length, byte))
            cur_byte = byte
            last_kind = kind

            if kind == "header":
                if rec is not None:
                    yield rec
                rec = FastaRecord(
                    file=str(path),
                    name=name,
                    header=payload,
                    seq_start_byte=None if is_gz else extra,
                )
            else:  # "seq"
                if rec is None:
                    raise ValueError(
                        "internal error: seq event without a current record"
                    )
                if (
                    not rec.markers
                    and not is_gz
                    and rec.seq_start_byte is not None
                ):
                    # 锚点 marker：从第一个碱基开始扫描总是安全的。
                    rec.markers.append((0, rec.seq_start_byte))
                _count_into(rec, payload, limit_bases)
        if rec is not None:
            yield rec


def load_fasta_index(
    path: str | Path,
    chunk_size: int = 1 << 20,
    cache_dir: Optional[str | Path] = None,
) -> Dict[str, FastaRecord]:
    """一次流式扫描；返回 {contig_name: FastaRecord}。

    设置 ``cache_dir`` 时，records 由持久化缓存提供 / 写入
    持久化缓存（见 :func:`load_fasta_records_cached`）；当
    ``cache_dir=None`` 时直接扫描文件（旧行为）。
    """
    if cache_dir is not None:
        return {
            r.name: r
            for r in load_fasta_records_cached(path, chunk_size=chunk_size, cache_dir=cache_dir)
        }
    return {r.name: r for r in iter_fasta_records(path, chunk_size=chunk_size)}


# ---------------------------------------------------------------------------
# 持久化 record/index 缓存
# ---------------------------------------------------------------------------
#
# 一个多 GB assembly 的每 record 元数据（header、length、碱基计数、
# 稀疏字节 marker）是一个小型 JSON 文档。重建它需要一次完整的
# 流式扫描；从缓存加载只需读取一个小文件。缓存
# 位于 ``artifacts/cache/fasta`` 下（绝不放在 ``dataset/``），以
# 归一化的源路径为键，并在每次加载时校验：
#
#   * ``schema_version``   -- 缓存文件本身的磁盘布局
#   * ``parser_version``   -- 流式解析器 / marker 的语义
#   * ``source.path``      -- 归一化的源路径（也是 sha256 键）
#   * ``source.size_bytes``-- 扫描时的文件大小
#   * ``source.mtime_ns``  -- 扫描时的纳秒级 mtime
#   * ``source.chunk_size``-- 构建 records 所用的 marker 间距
#
# 任何不匹配，或损坏 / 不可读的缓存文件，都会使该条目失效并
# 触发自动重建（扫描 + 原子替换）。只要大小或 mtime 变化，
# 这就能捕获 FASTA 的替换和编辑；它
# 有意不做 sha256 内容校验（那会违背
# 避免完整读取的目的）。

#: 缓存 JSON 文件的 schema。磁盘布局变化时递增。
CACHE_SCHEMA_VERSION: int = 1
#: 解析器语义版本。当 record 语义 / marker 放置变化时递增，
#: 以便过期的缓存被自动重建。
PARSER_VERSION: str = "1"

_DEFAULT_CACHE_REL = Path("artifacts") / "cache" / "fasta"


def default_fasta_cache_dir() -> Path:
    """仓库范围的默认缓存目录（``<repo>/artifacts/cache/fasta``）。

    缓存是生成的 artifacts：它们绝不能写入
    ``dataset/`` 下。
    """
    return Path(__file__).resolve().parent.parent / _DEFAULT_CACHE_REL


def fasta_cache_path(
    path: str | Path, cache_dir: Optional[str | Path] = None
) -> Path:
    """FASTA *path* 的确定性缓存文件路径（归一化路径的
    sha256；不是文件内容的）。"""
    path = Path(path)
    cache_dir = Path(cache_dir) if cache_dir is not None else default_fasta_cache_dir()
    digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"index-{digest}.json"


def _cache_is_valid(
    cache: Dict[str, object], path: Path, chunk_size: int
) -> Tuple[bool, str]:
    """根据当前文件状态校验已加载的缓存文档。"""
    if not isinstance(cache, dict):
        return False, "corrupt"
    if cache.get("schema_version") != CACHE_SCHEMA_VERSION:
        return False, "schema_version_mismatch"
    if cache.get("parser_version") != PARSER_VERSION:
        return False, "parser_version_mismatch"
    src = cache.get("source")
    if not isinstance(src, dict):
        return False, "corrupt"
    if src.get("path") != str(path):
        return False, "path_mismatch"
    try:
        st = path.stat()
    except OSError:
        return False, "unreadable"
    if src.get("size_bytes") != st.st_size:
        return False, "size_mismatch"
    if src.get("mtime_ns") != st.st_mtime_ns:
        return False, "mtime_mismatch"
    if src.get("chunk_size") != int(chunk_size):
        return False, "chunk_size_mismatch"
    if not isinstance(cache.get("records"), list):
        return False, "corrupt"
    return True, "ok"


def _cache_payload(
    records: Sequence[FastaRecord], path: Path, chunk_size: int
) -> Dict[str, object]:
    st = path.stat()
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "parser_version": PARSER_VERSION,
        "source": {
            "path": str(path),
            "size_bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "chunk_size": int(chunk_size),
        },
        "records": [r.to_dict() for r in records],
        "created_at": time.time(),
    }


def _atomic_write_json(payload: Dict[str, object], path: Path) -> None:
    """原子写入 JSON：临时文件 + fsync + ``os.replace`` + 目录 fsync。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    try:  # 尽力进行目录 fsync，使重命名持久化
        dfd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def save_fasta_records_cache(
    records: Sequence[FastaRecord],
    path: str | Path,
    chunk_size: int = 1 << 20,
    cache_dir: Optional[str | Path] = None,
) -> Path:
    """将 *records* 原子写入 *path* 的缓存；返回路径。"""
    path = Path(path)
    cp = fasta_cache_path(path, cache_dir=cache_dir)
    _atomic_write_json(_cache_payload(records, path, chunk_size), cp)
    return cp


def fasta_cache_status(
    path: str | Path,
    chunk_size: int = 1 << 20,
    cache_dir: Optional[str | Path] = None,
) -> Dict[str, object]:
    """检查 *path* + *chunk_size* 是否存在有效缓存。

    返回 ``{"hit": bool, "reason": str, "cache_path": str, "records": n}``，
    其中 *reason* 在命中时为 ``"ok"``，否则为 ``"missing"``、
    ``"schema_version_mismatch"``、``"parser_version_mismatch"``、
    ``"path_mismatch"``、``"size_mismatch"``、``"mtime_mismatch"``、
    ``"chunk_size_mismatch"``、``"corrupt"`` 或 ``"unreadable"`` 之一。
    """
    path = Path(path)
    cp = fasta_cache_path(path, cache_dir=cache_dir)
    if not cp.exists():
        return {"hit": False, "reason": "missing", "cache_path": str(cp), "records": None}
    try:
        with open(cp, "r", encoding="utf-8") as fh:
            cache = json.load(fh)
    except (OSError, ValueError):
        return {"hit": False, "reason": "corrupt", "cache_path": str(cp), "records": None}
    ok, reason = _cache_is_valid(cache, path, chunk_size)
    recs = cache.get("records") if isinstance(cache, dict) else None
    n = len(recs) if isinstance(recs, list) else None
    return {"hit": ok, "reason": reason, "cache_path": str(cp), "records": n}


def load_fasta_records_cached(
    path: str | Path,
    chunk_size: int = 1 << 20,
    cache_dir: Optional[str | Path] = None,
    use_cache: bool = True,
) -> List[FastaRecord]:
    """*path* 的有序 records，在缓存有效时由持久化缓存提供。

    缓存有效命中时不进行扫描：record 元数据（包括
    :func:`read_region` 使用的稀疏字节 marker）从缓存
    反序列化。在未命中或缓存无效（schema / parser version / path / size /
    mtime / chunk_size 不匹配，或文件损坏）时，只扫描 FASTA 一次
    并用 :func:`iter_fasta_records` 原子重建缓存。

    这里有意不支持 ``limit_bases``：缓存扫描
    始终是全量扫描。快速的有上限
    检查请直接使用 :func:`iter_fasta_records`。
    """
    path = Path(path)
    if use_cache:
        cp = fasta_cache_path(path, cache_dir=cache_dir)
        if cp.exists():
            try:
                with open(cp, "r", encoding="utf-8") as fh:
                    cache = json.load(fh)
            except (OSError, ValueError):
                cache = None
            if cache is not None:
                ok, _reason = _cache_is_valid(cache, path, chunk_size)
                if ok:
                    return [
                        FastaRecord.from_dict(r, file=str(path)) for r in cache["records"]
                    ]
    records = list(iter_fasta_records(path, chunk_size=chunk_size))
    if use_cache:
        save_fasta_records_cache(records, path, chunk_size, cache_dir=cache_dir)
    return records


# ---------------------------------------------------------------------------
# 区域 / 流访问
# ---------------------------------------------------------------------------


def _read_region_sequential(
    path: Path, name: str, start: int, end: int, chunk_size: int
) -> str:
    """通过从文件开头扫描来读取区域（gzip 或
    无 marker 的 records）。常数内存；O(file) 时间。"""
    out: List[str] = []
    have = 0
    need = end - start
    skip = start
    with open_maybe_gzip(path, "rb") as fh:
        for kind, rname, chunk, _byte, _extra in _scan_records(
            fh, chunk_size=chunk_size
        ):
            if kind != "seq" or rname != name:
                continue
            if skip >= len(chunk):
                skip -= len(chunk)
                continue
            take = chunk[skip : skip + (need - have)]
            out.append(take)
            have += len(take)
            if have >= need:
                break
            skip = 0
    if have < need:
        raise RuntimeError(
            f"unexpected EOF while reading {name}[{start}:{end}) from {path}"
        )
    return "".join(out)


def _read_region_from_byte(
    path: Path,
    name: str,
    start: int,
    end: int,
    byte_offset: int,
    anchor_base: int,
    chunk_size: int,
) -> str:
    """从 marker 字节开始读取区域。

    不变量：*byte_offset* 位于 *name* 的序列区域内部，
    *anchor_base* 是 *name* 中位于其之前的碱基数，因此
    从 *byte_offset* 到下一个 ``>`` 的文本恰好是该 record 的
    序列延续。
    """
    need = end - start
    skip = start - anchor_base  # 由 marker 选择保证 >= 0
    have = 0
    out: List[str] = []
    with open(path, "rb") as fh:
        fh.seek(byte_offset)
        while have < need:
            raw = fh.read(chunk_size)
            if not raw:
                raise RuntimeError(
                    f"unexpected EOF while reading {name}[{start}:{end}) from {path}"
                )
            text = _decode(raw)
            k = text.find(">")
            seq = _strip_ws(text if k == -1 else text[:k])
            if seq:
                if skip >= len(seq):
                    skip -= len(seq)
                else:
                    take = seq[skip : skip + (need - have)]
                    out.append(take)
                    have += len(take)
                    skip = 0
            if k != -1:
                if have < need:
                    raise RuntimeError(
                        f"region {name}[{start}:{end}) crossed a '>' header "
                        "boundary; internal marker inconsistency"
                    )
                break
    return "".join(out)


def read_region(
    path: str | Path,
    name: str,
    start: int,
    end: int,
    index: Optional[Dict[str, FastaRecord]] = None,
    chunk_size: int = 1 << 20,
) -> str:
    """返回 *path* 中 record *name* 的碱基 ``[start, end)``（0 基）。

    Args:
        index: 来自 :func:`load_fasta_index` 的预构建 ``{name: FastaRecord}``；
            省略时按需用相同的 ``chunk_size`` 构建
            （多一次流式扫描）。
        chunk_size: 必须与构建 *index* 时使用的 chunk_size 匹配；它只
            影响 marker 放置，不影响返回碱基的正确性。
    """
    path = Path(path)
    if index is None:
        index = load_fasta_index(path, chunk_size=chunk_size)
    rec = index.get(name)
    if rec is None:
        raise KeyError(f"record {name!r} not found in {path}")
    if start < 0 or end > rec.seq_length or end <= start:
        raise ValueError(
            f"region [{start},{end}) is invalid for {name!r} "
            f"(length {rec.seq_length})"
        )
    if _is_gzip_path(path) or not rec.markers:
        return _read_region_sequential(path, name, start, end, chunk_size)

    offsets = [m[0] for m in rec.markers]
    pos = bisect.bisect_right(offsets, start) - 1
    if pos < 0:
        raise RuntimeError(
            f"no marker with base <= {start} for {name!r} (internal error)"
        )
    anchor_base, byte_offset = rec.markers[pos]
    return _read_region_from_byte(
        path, name, start, end, byte_offset, anchor_base, chunk_size
    )


def stream_contig(
    path: str | Path, name: str, chunk_size: int = 1 << 20
) -> Iterator[str]:
    """流式读取 record *name* 的序列块（常数内存）。"""
    with open_maybe_gzip(path, "rb") as fh:
        for kind, rname, chunk, _byte, _extra in _scan_records(
            fh, chunk_size=chunk_size
        ):
            if kind == "seq" and rname == name:
                yield chunk


__all__ = [
    "FASTA_SUFFIXES",
    "GZIP_SUFFIX",
    "VALID_FASTA_SUFFIXES",
    "CACHE_SCHEMA_VERSION",
    "PARSER_VERSION",
    "is_fasta_path",
    "find_fasta_files",
    "file_metadata",
    "open_maybe_gzip",
    "FastaRecord",
    "iter_fasta_records",
    "load_fasta_index",
    "default_fasta_cache_dir",
    "fasta_cache_path",
    "fasta_cache_status",
    "save_fasta_records_cache",
    "load_fasta_records_cached",
    "read_region",
    "stream_contig",
]

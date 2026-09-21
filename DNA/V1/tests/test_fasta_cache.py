"""FASTA record/index 持久化缓存（``dna_lm.fasta``）的测试。

该缓存从 ``artifacts/cache/fasta`` 下经过校验的 JSON 文档中，提供 FASTA
文件的逐 record 元数据（name、header、length、A/C/G/T/N/其它计数、稀疏
byte marker），使得 train / evaluate / resume 无需重新扫描数 GB 的
assembly。在 Genesis2.5.1 中运行：

    conda run -n Genesis2.5.1 python -m pytest tests/test_fasta_cache.py -q

此处覆盖：

1. ``FastaRecord`` JSON 往返保留所有字段，包括稀疏 marker；
2. cache miss -> 恰好扫描一次 + 原子写入缓存（无 tmp 残留）；
3. cache hit -> 零次扫描、record 完全相同、``fasta_cache_status`` 命中；
4. mtime / size / chunk_size / schema / parser-version 变化以及 JSON 损坏
   时失效 -> 自动重建；
5. 缓存的 record 驱动 ``read_region``（marker 兼容性）；
6. gzip FASTA 缓存；
7. ``build_training_loaders`` 集成：首次构建扫描，第二次命中；
   ``data.cache=False`` 禁用缓存写入。
"""

from __future__ import annotations

import gzip
import json
import os
import random
from pathlib import Path

import pytest

import dna_lm.fasta as fasta_mod
from dna_lm.fasta import (
    CACHE_SCHEMA_VERSION,
    PARSER_VERSION,
    FastaRecord,
    default_fasta_cache_dir,
    fasta_cache_path,
    fasta_cache_status,
    iter_fasta_records,
    load_fasta_index,
    load_fasta_records_cached,
    read_region,
    save_fasta_records_cache,
)
from dna_lm.training import TrainingConfig, build_training_loaders

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 辅助函数 / fixtures
# ---------------------------------------------------------------------------


def _write_synthetic_fasta(path: Path, seqs, line_width: int = 60) -> None:
    """将 ``{name: seq}`` 写为带折行的 FASTA 文件。"""
    body = []
    for name, seq in seqs.items():
        body.append(f">{name} some description")
        for i in range(0, len(seq), line_width):
            body.append(seq[i : i + line_width])
    path.write_text("\n".join(body) + "\n", encoding="ascii")


def _make_fasta(tmp_path, seed=7, n1=300_000, n2=120_000) -> Path:
    rng = random.Random(seed)
    seqs = {
        "chr1": "".join(rng.choice("ACGT") for _ in range(n1)),
        "chr2": "".join(rng.choice("ACGTN") for _ in range(n2)),
    }
    p = tmp_path / "synth.fa"
    _write_synthetic_fasta(p, seqs)
    return p


@pytest.fixture
def scan_counter(monkeypatch):
    """统计 ``dna_lm.fasta.iter_fasta_records`` 被进入的次数。"""
    state = {"n": 0}
    real = fasta_mod.iter_fasta_records

    def fake(path, chunk_size=1 << 20, limit_bases=None):
        state["n"] += 1
        return real(path, chunk_size=chunk_size, limit_bases=limit_bases)

    monkeypatch.setattr(fasta_mod, "iter_fasta_records", fake)
    return state


def _no_tmp_leftovers(cache_dir: Path) -> list:
    return sorted(p.name for p in cache_dir.glob("*.tmp*"))


# ---------------------------------------------------------------------------
# 序列化
# ---------------------------------------------------------------------------


def test_record_dict_roundtrip_preserves_sparse_markers(tmp_path):
    p = _make_fasta(tmp_path)
    chunk = 1 << 12
    recs = list(iter_fasta_records(p, chunk_size=chunk))
    assert recs and any(r.markers for r in recs)  # 存在稀疏 marker

    for r in recs:
        d = r.to_dict()
        assert json.loads(json.dumps(d)) == d  # 可 JSON 序列化
        r2 = FastaRecord.from_dict(d, file=str(p))
        assert r2 == r
        assert r2.markers == r.markers
        assert r2.seq_start_byte == r.seq_start_byte
        assert r2.counts == r.counts
        assert r2.truncated == r.truncated


def test_default_cache_dir_under_artifacts_not_dataset():
    d = default_fasta_cache_dir()
    assert d.is_absolute()
    assert "dataset" not in d.parts
    assert d.parts[-2:] == ("cache", "fasta")
    assert d == REPO_ROOT / "artifacts" / "cache" / "fasta"


# ---------------------------------------------------------------------------
# miss / hit 行为
# ---------------------------------------------------------------------------


def test_miss_scans_once_and_writes_atomic_cache(tmp_path, scan_counter):
    p = _make_fasta(tmp_path)
    cache_dir = tmp_path / "cache"
    chunk = 1 << 12

    recs = load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    assert scan_counter["n"] == 1
    assert len(recs) == 2

    cp = fasta_cache_path(p, cache_dir=cache_dir)
    assert cp.exists()
    assert _no_tmp_leftovers(cache_dir) == []  # 原子写入，无临时文件

    payload = json.loads(cp.read_text(encoding="utf-8"))
    assert payload["schema_version"] == CACHE_SCHEMA_VERSION
    assert payload["parser_version"] == PARSER_VERSION
    src = payload["source"]
    assert src["path"] == str(p)
    assert src["size_bytes"] == p.stat().st_size
    assert src["mtime_ns"] == p.stat().st_mtime_ns
    assert src["chunk_size"] == chunk
    assert len(payload["records"]) == 2


def test_hit_does_not_rescan_and_records_identical(tmp_path, scan_counter):
    p = _make_fasta(tmp_path)
    cache_dir = tmp_path / "cache"
    chunk = 1 << 12

    recs1 = load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    assert scan_counter["n"] == 1
    st = fasta_cache_status(p, chunk_size=chunk, cache_dir=cache_dir)
    assert st["hit"] is True and st["reason"] == "ok"
    assert st["records"] == 2

    recs2 = load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    assert scan_counter["n"] == 1  # 仍然只扫描一次：由缓存提供
    assert recs1 == recs2
    # ...且与对文件重新（参考）扫描的结果完全相同
    fresh = list(iter_fasta_records(p, chunk_size=chunk))
    assert recs2 == fresh


def test_load_fasta_index_with_cache_dir(tmp_path, scan_counter):
    p = _make_fasta(tmp_path)
    cache_dir = tmp_path / "cache"
    idx1 = load_fasta_index(p, chunk_size=1 << 12, cache_dir=cache_dir)
    assert scan_counter["n"] == 1
    assert set(idx1) == {"chr1", "chr2"}
    idx2 = load_fasta_index(p, chunk_size=1 << 12, cache_dir=cache_dir)
    assert scan_counter["n"] == 1  # 命中
    assert idx1 == idx2


# ---------------------------------------------------------------------------
# 失效 -> 自动重建
# ---------------------------------------------------------------------------


def test_invalidate_on_mtime_change(tmp_path, scan_counter):
    p = _make_fasta(tmp_path)
    cache_dir = tmp_path / "cache"
    chunk = 1 << 12
    load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    assert scan_counter["n"] == 1

    old = p.stat().st_mtime_ns
    os.utime(p, ns=(old + 5_000_000_000, old + 5_000_000_000))
    assert fasta_cache_status(p, chunk_size=chunk, cache_dir=cache_dir)["reason"] == "mtime_mismatch"

    recs = load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    assert scan_counter["n"] == 2  # 已重建
    assert len(recs) == 2
    # 且重建后的缓存再次有效
    assert fasta_cache_status(p, chunk_size=chunk, cache_dir=cache_dir)["hit"] is True


def test_invalidate_on_size_change(tmp_path, scan_counter):
    p = _make_fasta(tmp_path)
    cache_dir = tmp_path / "cache"
    chunk = 1 << 12
    load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    assert scan_counter["n"] == 1

    with open(p, "a", encoding="ascii") as fh:
        fh.write(">extra\nAAAA\n")  # 同时改变 size 和 mtime
    assert fasta_cache_status(p, chunk_size=chunk, cache_dir=cache_dir)["reason"] in (
        "size_mismatch", "mtime_mismatch",
    )
    recs = load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    assert scan_counter["n"] == 2
    assert [r.name for r in recs] == ["chr1", "chr2", "extra"]


def test_invalidate_on_chunk_size_change(tmp_path, scan_counter):
    p = _make_fasta(tmp_path)
    cache_dir = tmp_path / "cache"
    load_fasta_records_cached(p, chunk_size=1 << 12, cache_dir=cache_dir)
    assert scan_counter["n"] == 1

    assert fasta_cache_status(p, chunk_size=1 << 20, cache_dir=cache_dir)["reason"] == "chunk_size_mismatch"
    recs = load_fasta_records_cached(p, chunk_size=1 << 20, cache_dir=cache_dir)
    assert scan_counter["n"] == 2
    assert len(recs) == 2
    # 两种 chunk size 各自保持正确
    assert fasta_cache_status(p, chunk_size=1 << 12, cache_dir=cache_dir)["reason"] == "chunk_size_mismatch"


def test_invalidate_on_schema_or_parser_version_mismatch(tmp_path, scan_counter):
    p = _make_fasta(tmp_path)
    cache_dir = tmp_path / "cache"
    chunk = 1 << 12
    load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    cp = fasta_cache_path(p, cache_dir=cache_dir)

    payload = json.loads(cp.read_text(encoding="utf-8"))
    payload["schema_version"] = payload["schema_version"] + 100
    cp.write_text(json.dumps(payload), encoding="utf-8")
    assert fasta_cache_status(p, chunk_size=chunk, cache_dir=cache_dir)["reason"] == "schema_version_mismatch"
    load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    assert scan_counter["n"] == 2

    payload = json.loads(cp.read_text(encoding="utf-8"))
    payload["parser_version"] = "999"
    cp.write_text(json.dumps(payload), encoding="utf-8")
    assert fasta_cache_status(p, chunk_size=chunk, cache_dir=cache_dir)["reason"] == "parser_version_mismatch"
    load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    assert scan_counter["n"] == 3


def test_corrupt_cache_rebuilds(tmp_path, scan_counter):
    p = _make_fasta(tmp_path)
    cache_dir = tmp_path / "cache"
    chunk = 1 << 12
    load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    cp = fasta_cache_path(p, cache_dir=cache_dir)

    cp.write_text("{ not json at all", encoding="utf-8")
    assert fasta_cache_status(p, chunk_size=chunk, cache_dir=cache_dir)["reason"] == "corrupt"
    recs = load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    assert scan_counter["n"] == 2
    assert len(recs) == 2
    assert fasta_cache_status(p, chunk_size=chunk, cache_dir=cache_dir)["hit"] is True


def test_status_missing_when_no_cache(tmp_path):
    p = _make_fasta(tmp_path)
    st = fasta_cache_status(p, chunk_size=1 << 12, cache_dir=tmp_path / "nope")
    assert st["hit"] is False and st["reason"] == "missing"


# ---------------------------------------------------------------------------
# read_region 兼容性（稀疏 marker 在序列化后仍保留）
# ---------------------------------------------------------------------------


def test_cached_records_drive_read_region(tmp_path):
    rng = random.Random(1234)
    seqs = {
        "chr1": "".join(rng.choice("ACGT") for _ in range(400_000)),
        "chr2": "".join(rng.choice("ACGTN") for _ in range(150_000)),
        "chr3": "".join(rng.choice("ACGT") for _ in range(20_000)),
    }
    p = tmp_path / "regions.fa"
    _write_synthetic_fasta(p, seqs, line_width=70)
    cache_dir = tmp_path / "cache"
    chunk = 1 << 13

    recs = load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    idx = {r.name: r for r in recs}
    assert all(r.markers for r in recs)  # marker 已被缓存

    for name, seq in seqs.items():
        for _ in range(15):
            start = rng.randint(0, len(seq) - 2)
            end = rng.randint(start + 1, min(len(seq), start + 8000))
            got = read_region(p, name, start, end, index=idx, chunk_size=chunk)
            assert got == seq[start:end], (name, start, end)
        assert read_region(p, name, 0, len(seq), index=idx, chunk_size=chunk) == seq


def test_gzip_cache(tmp_path, scan_counter):
    rng = random.Random(99)
    seq = "".join(rng.choice("ACGT") for _ in range(50_000))
    p = tmp_path / "g.fa.gz"
    with gzip.open(p, "wt", encoding="ascii") as fh:
        fh.write(">chr1\n")
        for i in range(0, len(seq), 60):
            fh.write(seq[i : i + 60] + "\n")

    cache_dir = tmp_path / "cache"
    chunk = 1 << 12
    recs1 = load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    assert scan_counter["n"] == 1
    recs2 = load_fasta_records_cached(p, chunk_size=chunk, cache_dir=cache_dir)
    assert scan_counter["n"] == 1
    assert recs1 == recs2
    assert recs2[0].seq_start_byte is None and recs2[0].markers == []  # gzip：不支持随机访问
    idx = {r.name: r for r in recs2}
    assert read_region(p, "chr1", 100, 300, index=idx, chunk_size=chunk) == seq[100:300]


# ---------------------------------------------------------------------------
# training 流水线集成
# ---------------------------------------------------------------------------


def _synthetic_tree(tmp_path: Path) -> Path:
    root = tmp_path / "T2Ths1"
    root.mkdir()
    seqs = {
        "chr1": "".join(random.Random(1).choice("ACGT") for _ in range(40_000)),
        "chr21": "".join(random.Random(2).choice("ACGT") for _ in range(10_000)),
        "chr22": "".join(random.Random(3).choice("ACGT") for _ in range(10_000)),
        "chrM": "".join(random.Random(4).choice("ACGT") for _ in range(2_000)),
    }
    _write_synthetic_fasta(root / "hs1.fa", seqs)
    (root / "hs1.fa.mmi").write_text("minimap index, not fasta", encoding="ascii")
    return root


def _train_cfg(root: Path, cache_dir: Path, **data_extra) -> TrainingConfig:
    data = {
        "data_dir": str(root),
        "context_length": 32,
        "max_train_bases": 8_000,
        "max_val_bases": 3_000,
        "max_test_bases": 3_000,
        "cache_dir": str(cache_dir),
        "chunk_size": 4096,
        "seed": 42,
        "val_contigs": ["chr21"],
        "test_contigs": ["chr22"],
        "exclude_contigs": ["chrM"],
    }
    data.update(data_extra)
    return TrainingConfig.from_dict(
        {
            "seed": 42,
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "max_steps": 2,
            "num_workers": 0,
            "device": "cpu",
            "precision": "fp32",
            "max_unk_ratio": 1.0,
            "model": {"context_length": 32, "vocab_size": 9},
            "data": data,
        }
    )


def test_build_training_loaders_uses_cache(tmp_path, scan_counter):
    root = _synthetic_tree(tmp_path)
    cache_dir = tmp_path / "cache"
    cfg = _train_cfg(root, cache_dir)

    (tr1, va1, te1, plan1) = build_training_loaders(cfg)
    assert scan_counter["n"] == 1  # 一个文件 -> miss 时扫描一次
    assert plan1["val"][0].name == "chr21"
    assert plan1["test"][0].name == "chr22"

    (tr2, va2, te2, plan2) = build_training_loaders(cfg)
    assert scan_counter["n"] == 1  # cache hit：不重新扫描 hs1.fa
    assert plan2["val"][0].name == "chr21"
    # window 相同 -> training/eval stream 相同
    assert tr1.dataset.windows == tr2.dataset.windows
    assert va1.dataset.windows == va2.dataset.windows
    assert te1.dataset.windows == te2.dataset.windows


def test_build_training_loaders_cache_disabled(tmp_path, scan_counter):
    root = _synthetic_tree(tmp_path)
    cache_dir = tmp_path / "cache"
    cfg = _train_cfg(root, cache_dir, cache=False)

    build_training_loaders(cfg)
    build_training_loaders(cfg)
    assert scan_counter["n"] == 2  # 每次构建都会重新扫描
    assert list(cache_dir.glob("index-*.json")) == []  # 未写入任何内容


def test_save_fasta_records_cache_public(tmp_path):
    p = _make_fasta(tmp_path)
    cache_dir = tmp_path / "cache"
    recs = list(iter_fasta_records(p, chunk_size=1 << 12))
    cp = save_fasta_records_cache(recs, p, chunk_size=1 << 12, cache_dir=cache_dir)
    assert cp.exists()
    loaded = load_fasta_records_cached(p, chunk_size=1 << 12, cache_dir=cache_dir)
    assert loaded == recs

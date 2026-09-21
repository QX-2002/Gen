"""DNA 数据流水线的测试（tokenizer、streaming FASTA、datasets、
manifest 构建器）。在 Genesis2.5.1 conda 环境中运行：

    conda run -n Genesis2.5.1 python -m pytest tests/test_dna_data.py -q
"""

from __future__ import annotations

import gzip
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from dna_lm import (
    BASES,
    N_ID,
    PAD_ID,
    VOCAB,
    VOCAB_SIZE,
    DNAWindowDataset,
    DNATokenizer,
    SplitConfig,
    StrictTokenizationError,
    TokenizerError,
    build_datasets,
    build_split_plan,
    build_tokenizer,
    contig_infos_from_records,
    iter_fasta_records,
    find_fasta_files,
    is_fasta_path,
    make_deterministic_window_starts,
    make_train_windows,
    normalize_contig_name,
    read_region,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# tokenizer
# ---------------------------------------------------------------------------


def test_vocabulary_is_9_single_base():
    assert VOCAB == ["[PAD]", "[BOS]", "[EOS]", "[UNK]", "A", "C", "G", "T", "N"]
    assert VOCAB_SIZE == 9
    tok = DNATokenizer()
    assert tok.vocab_size == 9
    assert tok.base_token_ids == [4, 5, 6, 7, 8]
    assert (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id, tok.unk_token_id) == (
        0,
        1,
        2,
        3,
    )


def test_encode_decode_roundtrip():
    tok = DNATokenizer()
    assert tok.encode("ACGTN") == [4, 5, 6, 7, 8]
    assert tok.encode("acgtn") == [4, 5, 6, 7, 8]  # 大写归一化
    seq = "ACGTTGCAATNGG"
    assert tok.decode(tok.encode(seq)) == seq
    assert tok.decode_bases(tok.encode(seq)) == seq
    # 特殊 token
    ids = tok.encode("AC", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_token_id and ids[-1] == tok.eos_token_id
    assert tok.decode(ids, skip_special=True) == "AC"
    assert tok.decode(ids) == "[BOS]AC[EOS]"


def test_ambiguous_iupac_fuzzy_maps_to_n_and_counts():
    tok = DNATokenizer()
    stats = {"ambiguous": 0, "other": 0}
    ids = tok.encode("ACRYKAC", stats=stats)
    assert ids == [4, 5, 8, 8, 8, 4, 5]
    assert stats == {"ambiguous": 3, "other": 0}
    # N 是规范碱基，不计为 ambiguous
    ids = tok.encode("NNN", stats={"ambiguous": 0, "other": 0})
    assert ids == [8, 8, 8]


def test_strict_mode_rejects_non_canonical():
    tok = DNATokenizer()
    assert tok.encode("ACGT", strict=True) == [4, 5, 6, 7]
    with pytest.raises(StrictTokenizationError):
        tok.encode("ACRY", strict=True)
    with pytest.raises(StrictTokenizationError):
        tok.encode("ACGT-U", strict=True)


def test_other_characters_map_to_unk():
    tok = DNATokenizer()
    stats = {"ambiguous": 0, "other": 0}
    ids = tok.encode("AC.U1", stats=stats)
    assert ids == [4, 5, tok.unk_token_id, tok.unk_token_id, tok.unk_token_id]
    assert stats["other"] == 3


def test_tokenizer_serialization_roundtrip(tmp_path):
    tok = DNATokenizer()
    p = tmp_path / "tokenizer.json"
    tok.to_json(str(p))
    loaded = DNATokenizer.from_json(str(p))
    assert loaded == tok
    assert DNATokenizer.from_dict(tok.to_dict()) == tok
    with pytest.raises(TokenizerError):
        DNATokenizer.from_dict({"vocab": ["A", "C"]})


def test_build_tokenizer_compat():
    assert build_tokenizer({}) == DNATokenizer()
    assert build_tokenizer({"vocab_size": 9}) == DNATokenizer()
    with pytest.raises(TokenizerError):
        build_tokenizer({"tokenizer_family": "bpe"})


# ---------------------------------------------------------------------------
# streaming FASTA
# ---------------------------------------------------------------------------


def test_fasta_multiline_counts(tmp_path):
    p = tmp_path / "multi.fa"
    p.write_text(
        ">chr1 some description\n"
        "ACGTN\n"
        "acgtn\n"          # 小写 -> 按大写计数
        "RYK\n"            # IUPAC 有歧义 -> 'other'
        "U.-\n"            # 垃圾字符 -> 'other'
        ">chr2\n"
        "GGGG\n",
        encoding="ascii",
    )
    recs = list(iter_fasta_records(p))
    assert [r.name for r in recs] == ["chr1", "chr2"]
    assert recs[0].header == "chr1 some description"
    assert recs[0].seq_length == 5 + 5 + 3 + 3
    assert recs[0].counts == {"A": 2, "C": 2, "G": 2, "T": 2, "N": 2, "other": 6}
    assert recs[1].seq_length == 4
    assert recs[1].counts["G"] == 4


def test_fasta_single_line_long_record(tmp_path):
    """远长于 chunk size 的单行序列必须被正确解析，且绝不能被物化为
    单个字符串。"""
    chunk = 1 << 14  # 16 KiB
    rng = random.Random(7)
    n = 300_000
    seq = "".join(rng.choice("ACGTN") for _ in range(n))
    p = tmp_path / "single_line.fa"
    p.write_text(">chrLong\n" + seq + "\n", encoding="ascii")
    recs = list(iter_fasta_records(p, chunk_size=chunk))
    assert len(recs) == 1
    rec = recs[0]
    assert rec.seq_length == n
    assert sum(rec.counts.values()) == n
    # marker：每个 chunk 至少一个，第一个锚定在 base 0
    assert rec.markers[0][0] == 0
    assert len(rec.markers) > n // (2 * chunk)
    # region 读取与参考序列一致
    for start, end in [(0, 10), (chunk - 3, chunk + 7), (n // 2, n // 2 + 100), (n - 50, n)]:
        assert read_region(p, "chrLong", start, end) == seq[start:end]


def test_fasta_read_region_random_against_reference(tmp_path):
    """具有任意行宽的随机多 record 文件；每次 region 读取都必须等于
    参考切片（跨越行和 chunk 边界）。"""
    rng = random.Random(1234)
    chunk = 1 << 11  # 2 KiB -> 大量 marker
    records = []
    for ci in range(5):
        name = f"chr{ci + 1}"
        length = rng.randint(500, 30_000)
        seq = "".join(rng.choice("ACGTN") for _ in range(length))
        # 以随机宽度折行，包含一些长于 chunk 的行
        parts, i = [], 0
        while i < length:
            w = rng.choice([1, 7, 60, 5000, chunk + 100])
            parts.append(seq[i : i + w])
            i += w
        records.append((name, seq, "\n".join(parts)))
    body = []
    for name, _seq, wrapped in records:
        body.append(f">{name}")
        body.append(wrapped)
    p = tmp_path / "rand.fa"
    p.write_text("\n".join(body) + "\n", encoding="ascii")

    recs = list(iter_fasta_records(p, chunk_size=chunk))
    by_name = {r.name: r for r in recs}
    for name, seq, _wrapped in records:
        rec = by_name[name]
        assert rec.seq_length == len(seq), name
        for _ in range(25):
            start = rng.randint(0, len(seq) - 2)
            end = rng.randint(start + 1, min(len(seq), start + 5000))
            got = read_region(p, name, start, end, chunk_size=chunk)
            assert got == seq[start:end], (name, start, end)
        # 整条 contig 读取
        got_all = read_region(p, name, 0, len(seq), chunk_size=chunk)
        assert got_all == seq


def test_fasta_gzip_support(tmp_path):
    rng = random.Random(99)
    seq = "".join(rng.choice("ACGT") for _ in range(20_000))
    p = tmp_path / "g.fa.gz"
    with gzip.open(p, "wt", encoding="ascii") as fh:
        fh.write(">chr1\n")
        for i in range(0, len(seq), 60):
            fh.write(seq[i : i + 60] + "\n")
    recs = list(iter_fasta_records(p))
    assert recs[0].seq_length == len(seq)
    assert read_region(p, "chr1", 100, 300) == seq[100:300]
    assert read_region(p, "chr1", len(seq) - 20, len(seq)) == seq[-20:]
    with pytest.raises(KeyError):
        read_region(p, "nope", 0, 1)
    with pytest.raises(ValueError):
        read_region(p, "chr1", 5, 2)


def test_no_readline_used():
    """streaming parser 绝不能调用 ``readline``（3 GB 的单行 FASTA
    不得逐行读取）。"""
    src = REPO_ROOT / "dna_lm" / "fasta.py"
    text = src.read_text(encoding="utf-8")
    assert ".readline(" not in text


def test_fasta_discovery_strict_suffix(tmp_path):
    (tmp_path / "a.fa").write_text(">x\nAC\n")
    (tmp_path / "b.fasta").write_text(">x\nAC\n")
    (tmp_path / "c.fna").write_text(">x\nAC\n")
    (tmp_path / "d.fa.gz").write_bytes(gzip.compress(b">x\nAC\n"))
    (tmp_path / "e.fasta.gz").write_bytes(gzip.compress(b">x\nAC\n"))
    (tmp_path / "f.fna.gz").write_bytes(gzip.compress(b">x\nAC\n"))
    (tmp_path / "noise.mmi").write_text("junk")
    (tmp_path / "noise2.fa.mmi").write_text("junk")   # hs1.fa.mmi 风格
    (tmp_path / "noise3.fa.fai").write_text("junk")
    (tmp_path / "noise4.txt").write_text("junk")
    (tmp_path / "noise5.gz").write_bytes(gzip.compress(b">x\nAC\n"))  # 裸 .gz
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.fa").write_text(">x\nAC\n")
    files = [p.name for p in find_fasta_files(tmp_path)]
    assert sorted(files) == ["a.fa", "b.fasta", "c.fna", "d.fa.gz", "e.fasta.gz",
                             "f.fna.gz", "nested.fa"]
    assert is_fasta_path("hs1.fa")
    assert not is_fasta_path("hs1.fa.mmi")
    assert not is_fasta_path("hs1.fa.mmi.gz")


# ---------------------------------------------------------------------------
# 划分 / window
# ---------------------------------------------------------------------------


def _contig(name: str, length: int, file: str = "g.fa"):
    from dna_lm import ContigInfo

    c = name[3:]
    if c == "M":
        kind, canonical = "mito", False
    elif c in ("X", "Y"):
        kind, canonical = "sex", True
    elif c.isdigit():
        kind, canonical = "autosome", True
    else:
        kind, canonical = "other", False
    return ContigInfo(
        file=file,
        raw_name=name,
        name=name,
        kind=kind,
        canonical=canonical,
        length=length,
        counts={"A": length // 4, "C": length // 4, "G": length // 4,
                "T": length // 4, "N": 0, "other": 0},
    )


def test_normalize_contig_name():
    assert normalize_contig_name("chr1") == ("chr1", "autosome", True)
    assert normalize_contig_name("1") == ("chr1", "autosome", True)
    assert normalize_contig_name("chr21") == ("chr21", "autosome", True)
    assert normalize_contig_name("chrX") == ("chrX", "sex", True)
    assert normalize_contig_name("Y") == ("chrY", "sex", True)
    assert normalize_contig_name("chrM") == ("chrM", "mito", False)
    assert normalize_contig_name("MT") == ("chrM", "mito", False)
    assert normalize_contig_name("chrUn_KI270442v1")[1] == "other"


def test_split_plan_defaults():
    cfg = SplitConfig()
    contigs = [_contig(f"chr{i}", 100_000) for i in range(1, 23)]
    contigs += [_contig("chrX", 100_000), _contig("chrY", 100_000),
                _contig("chrM", 16_000), _contig("chrUn_decoy", 5_000)]
    plan = build_split_plan(contigs, cfg)
    assert [c.name for c in plan["val"]] == ["chr21"]
    assert [c.name for c in plan["test"]] == ["chr22"]
    train = {c.name for c in plan["train"]}
    assert train == {f"chr{i}" for i in range(1, 21)} | {"chrX", "chrY"}
    excluded = {c.name for c in plan["excluded"]}
    assert "chrM" in excluded and "chrUn_decoy" in excluded


def test_split_plan_no_sex_in_train():
    cfg = SplitConfig(include_sex_in_train=False)
    contigs = [_contig("chr1", 100_000), _contig("chr21", 50_000),
               _contig("chr22", 50_000), _contig("chrX", 60_000)]
    plan = build_split_plan(contigs, cfg)
    assert {c.name for c in plan["train"]} == {"chr1"}
    assert "chrX" in {c.name for c in plan["excluded"]}


def test_split_plan_fallback_when_chr21_missing():
    cfg = SplitConfig()
    contigs = [_contig("chr1", 200_000), _contig("chr2", 100_000),
               _contig("chr22", 90_000), _contig("chrM", 16_000)]
    plan = build_split_plan(contigs, cfg)
    # chr21 缺失 -> 最大的 canonical contig 确定性地作为 val
    assert [c.name for c in plan["val"]] == ["chr1"]
    assert [c.name for c in plan["test"]] == ["chr22"]
    assert plan["notes"], "fallback must be recorded"


def test_deterministic_window_starts():
    ctx = 10
    starts = make_deterministic_window_starts(100, ctx, 5)
    assert starts == make_deterministic_window_starts(100, ctx, 5)
    assert all(0 <= s <= 100 - ctx - 1 for s in starts)
    # contig 过短 -> 无 window
    assert make_deterministic_window_starts(ctx, ctx, 5) == []


def test_train_windows_reproducible_and_in_range():
    contigs = [_contig("chr1", 50_000), _contig("chr2", 30_000), _contig("chrX", 20_000)]
    ctx = 512
    a = make_train_windows(contigs, ctx, 20_000, seed=42, epoch=0)
    b = make_train_windows(contigs, ctx, 20_000, seed=42, epoch=0)
    assert a == b
    c = make_train_windows(contigs, ctx, 20_000, seed=43, epoch=0)
    assert a != c
    lengths = {c.name: c.length for c in contigs}
    for name, start in a:
        assert start + ctx + 1 <= lengths[name]  # 绝不跨越 contig 边界


def test_dataset_windows_shift_and_no_cross_contig(tmp_path):
    rng = random.Random(5)
    seqs = {
        "chr1": "".join(rng.choice("ACGT") for _ in range(4000)),
        "chr21": "".join(rng.choice("ACGT") for _ in range(3000)),
        "chr22": "".join(rng.choice("ACGT") for _ in range(3000)),
        "chrM": "".join(rng.choice("ACGT") for _ in range(500)),
    }
    p = tmp_path / "ds.fa"
    body = []
    for name, seq in seqs.items():
        body.append(f">{name}")
        for i in range(0, len(seq), 60):
            body.append(seq[i : i + 60])
    p.write_text("\n".join(body) + "\n", encoding="ascii")
    records = {p: list(iter_fasta_records(p))}

    cfg = SplitConfig(context_length=128, max_train_bases=50_000,
                      max_val_bases=10_000, max_test_bases=10_000, seed=1)
    built = build_datasets(records, cfg)
    plan = built["plan"]
    train_names = {c.name for c in plan["train"]}
    val_names = {c.name for c in plan["val"]}
    test_names = {c.name for c in plan["test"]}
    assert val_names == {"chr21"} and test_names == {"chr22"}
    # contig 级别无划分重叠
    assert not (train_names & val_names) and not (train_names & test_names)
    assert not (val_names & test_names)

    tok = DNATokenizer()
    for ds, expect in ((built["val"], val_names), (built["test"], test_names)):
        assert len(ds) > 0
        for wi, (file, name, start) in enumerate(ds.windows):
            assert name in expect
            assert start + cfg.context_length + 1 <= len(seqs[name])
            # 对照参考序列验证一位 shift
            seq = seqs[name][start : start + cfg.context_length + 1]
            ids = tok.encode(seq)
            inp, tgt = ds[wi]
            assert inp.tolist() == ids[: cfg.context_length]
            assert tgt.tolist() == ids[1 : cfg.context_length + 1]
            for i in range(1, cfg.context_length):
                assert inp[i].item() == tgt[i - 1].item()

    # 确定性 eval window：两次构建完全相同
    built2 = build_datasets(records, cfg)
    assert built2["val"].windows == built["val"].windows
    assert torch.equal(built2["val"][0][0], built["val"][0][0])
    # train window 可复现
    assert built2["train"].windows == built["train"].windows


def test_ignore_n_in_loss_masks_n_targets(tmp_path):
    """``SplitConfig.ignore_n_in_loss`` 将 N 目标改写为 PAD（按 pad-ignore
    约定从 loss/metrics 中排除），同时保持输入上下文中的 N 不变。使用
    chr21 的确定性 eval window（max_val_bases 足够大，覆盖所有合法
    start），因此保证 N 区块既会作为输入、也会作为目标出现。"""
    p = tmp_path / "n.fa"
    seq21 = ("ACGT" * 40) + ("NNNN" * 10) + ("ACGT" * 40)  # N 区块位于 160..199
    p.write_text(
        f">chr1\n{'ACGT'*200}\n>chr21\n{seq21}\n>chr22\n{'ACGT'*200}\n",
        encoding="ascii",
    )
    records = {p: list(iter_fasta_records(p))}
    tok = DNATokenizer()
    n_id = tok.base_token_ids[4]

    def _counts(ignore: bool):
        cfg = SplitConfig(context_length=8, max_train_bases=10_000,
                          max_val_bases=100_000, max_test_bases=2_000, seed=1,
                          ignore_n_in_loss=ignore)
        ds = build_datasets(records, cfg)["val"]
        assert len(ds) > 0
        inp_n = tgt_n = tgt_pad = 0
        for i in range(len(ds)):
            inp, tgt = ds[i]
            inp_n += int((inp == n_id).sum().item())
            tgt_n += int((tgt == n_id).sum().item())
            tgt_pad += int((tgt == PAD_ID).sum().item())
        return inp_n, tgt_n, tgt_pad

    inp_on, tgt_on, pad_on = _counts(ignore=True)
    inp_off, tgt_off, pad_off = _counts(ignore=False)
    # 无论哪种情况，N 区块都出现在输入上下文中
    assert inp_on == inp_off and inp_on > 0
    # 启用 masking 后不再有 N 目标，且恰好这些位置变为 PAD
    assert tgt_on == 0 and tgt_off > 0
    assert pad_on == pad_off + tgt_off


def test_unlimited_train_windows_are_lazy_and_epoch_deterministic(tmp_path):
    p = tmp_path / "lazy.fa"
    seq1 = "ACGT" * 3000
    p.write_text(f">chr1\n{seq1}\n>chr21\n{'A'*2000}\n>chr22\n{'C'*2000}\n", encoding="ascii")
    records = {p: list(iter_fasta_records(p))}
    cfg = SplitConfig(context_length=128, max_train_bases=None,
                      max_val_bases=1000, max_test_bases=1000, seed=42)
    a = build_datasets(records, cfg)["train"]
    b = build_datasets(records, cfg)["train"]
    assert a.windows == []  # 不会物化数百万/数十亿个元组
    assert len(a) == len(seq1) // 129
    assert a._lazy_window_at(0) == b._lazy_window_at(0)
    first_epoch = [a._lazy_window_at(i) for i in range(10)]
    a.set_epoch(1)
    assert [a._lazy_window_at(i) for i in range(10)] != first_epoch
    inp, tgt = a[0]
    assert inp.shape == tgt.shape == (128,)
    assert torch.equal(inp[1:], tgt[:-1])


# ---------------------------------------------------------------------------
# inspect_genome manifest
# ---------------------------------------------------------------------------


def _make_synthetic_tree(tmp_path: Path) -> Path:
    root = tmp_path / "T2Ths1"
    root.mkdir()
    seqs = {
        "chr1": "".join(random.Random(1).choice("ACGT") for _ in range(20_000)),
        "chr21": "".join(random.Random(2).choice("ACGT") for _ in range(5_000)),
        "chr22": "".join(random.Random(3).choice("ACGT") for _ in range(5_000)),
        "chrM": "".join(random.Random(4).choice("ACGT") for _ in range(1_000)),
    }
    body = []
    for name, seq in seqs.items():
        body.append(f">{name} desc")
        for i in range(0, len(seq), 50):
            body.append(seq[i : i + 50])
    (root / "hs1.fa").write_text("\n".join(body) + "\n", encoding="ascii")
    (root / "hs1.fa.mmi").write_text("minimap index, not fasta")
    (root / "hs1.mmi").write_text("minimap index, not fasta")
    return root


def test_inspect_genome_manifest(tmp_path):
    sys.path.insert(0, str(REPO_ROOT))
    from scripts.inspect_genome import build_manifest

    root = _make_synthetic_tree(tmp_path)
    out = tmp_path / "manifests" / "genome_manifest.json"
    cfg = SplitConfig(context_length=64, max_train_bases=100_000,
                      max_val_bases=10_000, max_test_bases=10_000, seed=42)
    m = build_manifest(root, out, cfg)

    # 文件选择：只采用 hs1.fa；.mmi 绝不会被当作 FASTA
    assert set(m["files"].keys()) == {str(root / "hs1.fa")}
    assert m["selection"]["primary_file"] == str(root / "hs1.fa")
    # contig 统计
    contigs = {c["name"]: c for c in m["contigs"]}
    assert set(contigs) == {"chr1", "chr21", "chr22", "chrM"}
    assert contigs["chr1"]["length"] == 20_000
    base_sum = sum(contigs["chr1"]["counts"][b] for b in "ACGT")
    assert base_sum == 20_000
    # 划分
    assert m["splits"]["val"]["contigs"] == ["chr21"]
    assert m["splits"]["test"]["contigs"] == ["chr22"]
    assert m["splits"]["train"]["contigs"] == ["chr1"]
    assert "chrM" in [e["name"] for e in m["splits"]["excluded"]]
    chr21_entry = [c for c in m["contigs"] if c["name"] == "chr21"][0]
    assert chr21_entry["split"] == "val"
    # 存在 metadata
    assert "generated_at" in m and "code_version" in m and "config" in m
    assert m["config"]["context_length"] == 64

    # 复用：无 --force 的第二次调用不得重新扫描（时间戳相同）
    m2 = build_manifest(root, out, cfg)
    assert m2["generated_at"] == m["generated_at"]
    # --force 会重建
    m3 = build_manifest(root, out, cfg, force=True)
    assert m3["generated_at"] != m["generated_at"]


def test_inspect_genome_cli_subprocess(tmp_path):
    root = _make_synthetic_tree(tmp_path)
    out = tmp_path / "m.json"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "inspect_genome.py"),
        "--data-root", str(root),
        "--out", str(out),
        "--context-length", "64",
        "--max-train-bases", "100000",
        "--quiet",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT, timeout=180)
    assert res.returncode == 0, res.stderr
    data = json.loads(out.read_text())
    assert data["splits"]["val"]["contigs"] == ["chr21"]
    assert data["splits"]["test"]["contigs"] == ["chr22"]
    assert "chr1" in data["splits"]["train"]["contigs"]

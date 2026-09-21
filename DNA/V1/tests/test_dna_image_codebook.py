"""Codebook 测试（spec §18 第 5-6、17 项）。"""

from __future__ import annotations

import json

import pytest

from dna_image.codebook import (
    CANDIDATES_PER_NIBBLE,
    N_NIBBLES,
    Codebook,
    build_codebook,
    load_codebook,
    save_codebook,
    verify_checksum,
)

pytestmark = pytest.mark.codebook

CB_PATH = "artifacts/codebooks/codebook_v1.json"


@pytest.fixture(scope="module")
def codebook() -> Codebook:
    return load_codebook(CB_PATH)


def test_exhaustive_reversibility(codebook):
    """每个 nibble：K 个候选，全部解码回该 nibble。"""
    codebook.validate()
    for nib in range(N_NIBBLES):
        cws = codebook.candidates(nib)
        assert len(cws) == CANDIDATES_PER_NIBBLE
        for cw in cws:
            assert len(cw) == 4
            assert codebook.nibble_of(cw) == nib


def test_sets_disjoint(codebook):
    all_cws = []
    for nib in range(N_NIBBLES):
        all_cws.extend(codebook.candidates(nib))
    assert len(all_cws) == N_NIBBLES * CANDIDATES_PER_NIBBLE
    assert len(set(all_cws)) == len(all_cws)


def test_codeword_rules(codebook):
    for nib in range(N_NIBBLES):
        for cw in codebook.candidates(nib):
            assert set(cw) <= set("ACGT")
            gc = cw.count("C") + cw.count("G")
            assert 1 <= gc <= 3
            assert max(len(r) for r in (cw,)) >= 1
            # codeword 内 homopolymer <= 3
            best = run = 1
            for a, b in zip(cw, cw[1:]):
                run = run + 1 if a == b else 1
                best = max(best, run)
            assert best <= 3


def test_checksum_stable(codebook):
    """使用相同 seed 重建得到相同的 checksum。"""
    body = build_codebook()
    assert body["checksum"] == codebook.checksum
    assert verify_checksum(body)


def test_checksum_detects_tampering(codebook, tmp_path):
    path = tmp_path / "tampered.json"
    body = json.loads(open(CB_PATH, encoding="utf-8").read())
    # 在 nibble 之间交换两个 codeword
    a = body["forward"]["00"][0]
    b = body["forward"]["01"][0]
    body["forward"]["00"][0] = b
    body["forward"]["01"][0] = a
    with pytest.raises(ValueError, match="checksum"):
        Codebook(body)


def test_unknown_codeword_fails(codebook):
    with pytest.raises(ValueError, match="未知 codeword"):
        codebook.nibble_of("AAAA")  # GC=0，永远不会出现在 codebook 中
    with pytest.raises(ValueError, match="未知 codeword"):
        codebook.nibble_of("NNNN")


def test_balance_stats(codebook):
    stats = codebook.body["balance_stats"]
    # 每个 nibble 的每种 first base 恰好出现 2 次
    for g in range(N_NIBBLES):
        fb = stats["first_base_counts"][str(g)]
        assert fb == {"A": 2, "C": 2, "G": 2, "T": 2}
    # GC：每个 nibble 为 6 个 GC2 + 1 个 GC1 + 1 个 GC3 -> 均值恰好为 2.0
    assert stats["gc_mean_min"] == 2.0 and stats["gc_mean_max"] == 2.0
    assert stats["gc_distribution"] == {"1": 16, "2": 96, "3": 16}
    # last-base 总数均衡为 32/32/32/32
    assert stats["last_base_total"] == {"A": 32, "C": 32, "G": 32, "T": 32}


def test_rebuild_is_identical(codebook, tmp_path):
    out = tmp_path / "cb.json"
    save_codebook(build_codebook(), out)
    cb2 = load_codebook(out)
    assert cb2.checksum == codebook.checksum
    assert cb2.forward == codebook.forward

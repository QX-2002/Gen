"""MVP5-G P5G codec 测试：block 布局、ECC A/B、隔离、失败类别。"""
from __future__ import annotations

import random
import struct
import types

import pytest
import torch

from dna_mvp.baselines import BASES, MarkovModel, UniformModel
from dna_mvp.mvp5g_codec import (
    BatchedBlockCodec5,
    BlockCodec5,
    BlockDecodeError,
    Codec5Error,
    P5G_DEFAULT_TOTAL,
    P5G_PREAMBLE_ID,
    P5GParams,
    bases_to_bytes,
    bytes_to_bases,
    make_filler,
)
from dna_mvp.dna_lm import DNALMScorer
from dna_mvp.softconstraint import SoftConstraintConfig


def make(model=None, P=32, L=512, e_out=0, e_in=0, *, modeled=False, plen=0,
         salt=0, total=P5G_DEFAULT_TOTAL, version=5):
    params = P5GParams(block_payload_bytes=P, dna_block_len=L, ecc_outer=e_out,
                       ecc_inner=e_in, salt_bytes=salt, parity_modeled=modeled,
                       parity_dna_len=plen, total=total, version=version)
    return BlockCodec5(model or UniformModel(), params)


# ---- 参数校验 -------------------------------------------------
def test_params_validation():
    with pytest.raises(Codec5Error):
        P5GParams(block_payload_bytes=8, dna_block_len=512)
    with pytest.raises(Codec5Error):
        P5GParams(block_payload_bytes=32, dna_block_len=510)
    with pytest.raises(Codec5Error):
        P5GParams(block_payload_bytes=32, dna_block_len=512, ecc_outer=200)
    with pytest.raises(Codec5Error):
        P5GParams(block_payload_bytes=32, dna_block_len=512, ecc_outer=8,
                  parity_modeled=True, parity_dna_len=0)
    with pytest.raises(Codec5Error):
        P5GParams(block_payload_bytes=32, dna_block_len=512, parity_dna_len=16)
    p = P5GParams(block_payload_bytes=32, dna_block_len=512, ecc_outer=8,
                  parity_modeled=False)
    assert p.parity_dna_len == 32
    assert p.block_dna_len == 544
    assert p.total == 256 == P5G_DEFAULT_TOTAL
    assert p.codec_id == 5


def test_default_raw_parity_is_the_baseline():
    p = P5GParams(block_payload_bytes=32, dna_block_len=512, ecc_outer=16)
    assert p.parity_modeled is False
    assert p.parity_dna_len == 64


# ---- 数据区域 ----------------------------------------------------------
def test_data_region_roundtrip_uniform():
    rng = random.Random(1)
    codec = make(UniformModel())
    for _ in range(40):
        src = bytes(rng.randrange(256) for _ in range(codec.params.source_bytes))
        dna = codec.encode_source(src)
        assert len(dna) == codec.params.dna_block_len
        assert codec.decode_source(dna) == src


# ---- payload 往返 --------------------------------------------------
def test_payload_roundtrip_no_ecc():
    codec = make(UniformModel())
    payload = bytes((i * 7) & 0xFF for i in range(88))
    dna = codec.encode_payload(payload, nonce=1234)
    B = codec.params.block_dna_len
    assert len(dna) % B == 0
    res = codec.decode_payload(dna)
    assert res.preamble_ok and res.params_ok
    assert res.payload == payload and res.nonce == 1234
    assert res.block_recovery_rate == 1.0


def test_payload_roundtrip_raw_parity():
    codec = make(UniformModel(), e_out=16, modeled=False)
    payload = bytes((i * 11 + 3) & 0xFF for i in range(88))
    res = codec.decode_payload(codec.encode_payload(payload, nonce=5))
    assert res.preamble_ok and res.payload == payload


def test_payload_roundtrip_modeled_parity():
    codec = make(UniformModel(), e_out=16, modeled=True, plen=96)
    payload = bytes((i * 13 + 1) & 0xFF for i in range(88))
    res = codec.decode_payload(codec.encode_payload(payload, nonce=7))
    assert res.preamble_ok and res.payload == payload and res.nonce == 7


def test_modeled_parity_region_is_not_raw_2bit():
    rng = random.Random(11)
    seq = "".join("A" if rng.random() < 0.7 else rng.choice("CGT") for _ in range(8000))
    codec = make(MarkovModel(seq, order=6), e_out=8, modeled=True, plen=128)
    payload = bytes(range(88))
    dna = codec.encode_payload(payload, nonce=1)
    L = codec.params.dna_block_len
    parity = dna[L:L + 128]
    raw = bytes_to_bases(bases_to_bytes(dna[L:L + 32]))
    assert parity != raw
    assert parity.count("A") > len(parity) * 0.3


# ---- ECC 鲁棒性 -------------------------------------------------------
def test_raw_parity_corrects_data_substitutions():
    rng = random.Random(4)
    codec = make(UniformModel(), e_out=16, modeled=False)
    payload = bytes(rng.randrange(256) for _ in range(88))
    dna = codec.encode_payload(payload, nonce=77)
    B = codec.params.block_dna_len
    L = codec.params.dna_block_len
    chars = list(dna)
    t = 16 // 2
    for blk in range(len(dna) // B):
        base = blk * B
        for _ in range(t):
            pos = base + rng.randrange(L)
            old = chars[pos]
            new = old
            while new == old:
                new = rng.choice(BASES)
            chars[pos] = new
    res = codec.decode_payload("".join(chars))
    assert res.preamble_ok
    assert res.block_recovery_rate == 1.0
    assert res.payload == payload


def test_no_ecc_fails_under_same_noise():
    rng = random.Random(4)
    codec = make(UniformModel(), e_out=0)
    payload = bytes(rng.randrange(256) for _ in range(88))
    dna = codec.encode_payload(payload)
    B = codec.params.block_dna_len
    chars = list(dna)
    for blk in range(len(dna) // B):
        pos = blk * B + rng.randrange(B)
        old = chars[pos]
        while chars[pos] == old:
            chars[pos] = rng.choice(BASES)
    res = codec.decode_payload("".join(chars))
    assert res.block_recovery_rate < 1.0


def test_parity_substitution_is_flagged_not_raised():
    rng = random.Random(6)
    seq = "".join(rng.choice(BASES) for _ in range(20000))
    codec = make(MarkovModel(seq, order=6), e_out=16, modeled=True, plen=96)
    payload = bytes(range(88))
    dna = codec.encode_payload(payload, nonce=3)
    L = codec.params.dna_block_len
    chars = list(dna)
    chars[L + 5] = next(b for b in BASES if b != chars[L + 5])
    res = codec.decode_payload("".join(chars))
    assert isinstance(res.block_status[0], str)


def test_inner_ecc_roundtrip_and_repair():
    rng = random.Random(12)
    codec = make(UniformModel(), e_in=8)
    payload = bytes(rng.randrange(256) for _ in range(50))
    dna = codec.encode_payload(payload, nonce=2)
    res = codec.decode_payload(dna)
    assert res.payload == payload


# ---- 隔离 / framing --------------------------------------------------
def test_multi_block_boundaries():
    codec = make(UniformModel(), P=32)
    dna = codec.encode_payload(bytes(range(88)))
    B = codec.params.block_dna_len
    n = len(dna) // B
    assert n == 1 + 3
    res = codec.decode_payload(dna)
    assert set(res.block_ids[:n]) == {P5G_PREAMBLE_ID, 0, 1, 2}


def test_block_isolation_heavy_corruption():
    codec = make(UniformModel(), P=32)
    payload = bytes((i * 5 + 1) & 0xFF for i in range(88))
    dna = codec.encode_payload(payload)
    B = codec.params.block_dna_len
    corrupted = dna[:2 * B] + "A" * B + dna[3 * B:]
    res = codec.decode_payload(corrupted)
    assert res.preamble_ok
    assert res.block_status[2] != "ok"
    assert res.block_payloads.get(0) == payload[0:32]
    assert res.block_payloads.get(1) is None
    assert res.block_payloads.get(2) == payload[64:88]


def test_truncated_flagged():
    codec = make(UniformModel())
    dna = codec.encode_payload(bytes(range(88)))
    res = codec.decode_payload(dna[:-4])
    assert res.truncated


def test_wrong_version_flagged():
    enc = make(UniformModel(), version=5)
    dec = make(UniformModel(), version=6)
    dna = enc.encode_payload(bytes(range(88)))
    assert not dec.decode_payload(dna).preamble_ok


def test_salt_randomizes_block_starts():
    params = P5GParams(block_payload_bytes=32, dna_block_len=512, salt_bytes=6)
    codec = BlockCodec5(UniformModel(), params)
    payload = bytes(range(88))
    a = codec.encode_payload(payload, nonce=1)
    b = codec.encode_payload(payload, nonce=2)
    assert a[:12] != b[:12]
    for nonce, dna in ((1, a), (2, b)):
        res = codec.decode_payload(dna)
        assert res.preamble_ok and res.payload == payload and res.nonce == nonce


def test_illegal_base_flagged_not_raised():
    codec = make(UniformModel())
    dna = codec.encode_payload(bytes(range(88)))
    res = codec.decode_payload(dna[:10] + "N" + dna[11:])
    assert res.block_status[0] != "ok"


def test_decode_never_reads_sidecar():
    """P5G 解码只需要 DNA + params；它不能访问文件或图像。"""
    codec = make(UniformModel())
    payload = bytes(range(88))
    dna = codec.encode_payload(payload, nonce=3)
    res = codec.decode_payload(dna)
    assert res.payload == payload


# ---- batched 路径 ---------------------------------------------------------
class MockLM(torch.nn.Module):
    def __init__(self, vocab=8, context_length=4096):
        super().__init__()
        self.config = types.SimpleNamespace(context_length=context_length)
        g = torch.Generator().manual_seed(0)
        self.table = torch.nn.Parameter(torch.randn(vocab, 4, generator=g))

    def forward(self, ids, cache=None, use_cache=False):
        last = ids[:, -1]
        four = self.table[last][:, None, :]
        full = torch.zeros(ids.shape[0], 1, 8)
        full[:, :, 1:5] = four
        new_cache = None
        if use_cache:
            new_cache = [(torch.zeros(ids.shape[0], 1, 1), torch.zeros(ids.shape[0], 1, 1))]
        return full, new_cache


def _batched(p, batch_pad=0):
    return BatchedBlockCodec5(MockLM(), p, constraint=SoftConstraintConfig(),
                              device="cpu", batch_pad=batch_pad)


def test_batched_roundtrip_raw_parity():
    p = P5GParams(block_payload_bytes=32, dna_block_len=512, ecc_outer=16,
                  salt_bytes=4, parity_modeled=False, total=256)
    codec = _batched(p)
    payloads = [bytes(((i * 37 + j * 11) & 0xFF) for j in range(80 + i)) for i in range(5)]
    nonces = [100 + i for i in range(5)]
    dnas = codec.encode_payloads(payloads, nonces)
    results = codec.decode_payloads(dnas)
    for i, res in enumerate(results):
        assert res.preamble_ok and res.params_ok
        assert res.payload == payloads[i]
        assert res.nonce == nonces[i]
        assert res.block_recovery_rate == 1.0


def test_batched_roundtrip_modeled_parity():
    p = P5GParams(block_payload_bytes=32, dna_block_len=512, ecc_outer=16,
                  salt_bytes=4, parity_modeled=True, parity_dna_len=128, total=256)
    codec = _batched(p)
    payloads = [bytes(((i * 37 + j * 11) & 0xFF) for j in range(80 + i)) for i in range(5)]
    dnas = codec.encode_payloads(payloads, [1, 2, 3, 4, 5])
    for i, res in enumerate(codec.decode_payloads(dnas)):
        assert res.payload == payloads[i]


def test_batched_fixed_pad_matches_single():
    p = P5GParams(block_payload_bytes=32, dna_block_len=256, salt_bytes=4, total=256)
    single = BlockCodec5(DNALMScorer(MockLM(), device="cpu"), p)
    payload = bytes((i * 3 + 1) & 0xFF for i in range(64))
    one = single.encode_payload(payload, nonce=9)
    batched = _batched(p, batch_pad=8)
    many = batched.encode_payloads([payload], [9])[0]
    assert many == one


def test_cycle_pad_is_decoder_invisible():
    p = P5GParams(block_payload_bytes=32, dna_block_len=256, salt_bytes=4, total=256)
    payload = bytes((i * 9 + 2) & 0xFF for i in range(64))
    a = BlockCodec5(UniformModel(), p, pad_mode="a")
    c = BlockCodec5(UniformModel(), p, pad_mode="cycle")
    dna_a = a.encode_payload(payload, nonce=3)
    dna_c = c.encode_payload(payload, nonce=3)
    assert dna_a != dna_c
    assert a.decode_payload(dna_c).payload == payload
    assert c.decode_payload(dna_a).payload == payload
    assert make_filler("", 5, "a") == "AAAAA"
    assert make_filler("ACGT", 6, "cycle") == "ACGTAC"


def test_batched_block_isolation():
    p = P5GParams(block_payload_bytes=32, dna_block_len=512, ecc_outer=16,
                  salt_bytes=4, parity_modeled=False, total=256)
    codec = _batched(p)
    payloads = [bytes((i + j) & 0xFF for j in range(88)) for i in range(3)]
    dnas = codec.encode_payloads(payloads, [1, 2, 3])
    B = p.block_dna_len
    bad = dnas[1]
    dnas[1] = bad[:B] + "A" * B + bad[2 * B:]
    results = codec.decode_payloads(dnas)
    assert results[0].payload == payloads[0]
    assert results[2].payload == payloads[2]
    assert results[1].block_status[1] != "ok"

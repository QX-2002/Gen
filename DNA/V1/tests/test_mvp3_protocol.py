"""MVP3 P3 block codec 测试：framing、isolation、outer ECC、failure modes。"""
from __future__ import annotations

import random

import pytest

from dna_mvp.baselines import BASES, MarkovModel, UniformModel
from dna_mvp.ecc import rs_short_decode, rs_short_encode
from dna_mvp.protocol3 import (
    BlockCodec3,
    BlockDecodeError,
    Codec3Error,
    P3_PREAMBLE_ID,
    P3Params,
)


def make_codec(model=None, P=32, L=512, e_in=0, e_out=0, version=3):
    params = P3Params(P, L, e_in, e_out, version=version)
    return BlockCodec3(model or UniformModel(), params)


def longest_close_length(model, source, primer=""):
    """源数据发出的 inner 长度（模拟 encode 的私有辅助函数）。"""
    codec = make_codec(model, P=32, L=100000)
    dna = codec.encode_source(source)
    return len(dna.rstrip("A"))


def test_params_validation():
    with pytest.raises(Codec3Error):
        P3Params(8, 512)  # payload 太小，无法容纳 preamble
    with pytest.raises(Codec3Error):
        P3Params(32, 510)  # 不是 4 的倍数
    with pytest.raises(Codec3Error):
        P3Params(32, 512, ecc_outer=200)  # 128 + 200 > 255


def test_inner_source_roundtrip_uniform():
    rng = random.Random(1)
    codec = make_codec(UniformModel())
    for _ in range(50):
        src = bytes(rng.randrange(256) for _ in range(codec.params.source_bytes))
        dna = codec.encode_source(src)
        assert len(dna) == codec.params.dna_block_len
        assert codec.decode_source(dna) == src


def test_source_lengths_fit_dna_block():
    rng = random.Random(2)
    codec = make_codec(UniformModel(), L=1020)
    src = bytes(rng.randrange(256) for _ in range(codec.params.source_bytes))
    emitted = len(codec.encode_source(src).rstrip("A"))
    # uniform 编码需要接近 2 bits/base
    assert 8 * codec.params.source_bytes // 2 - 20 <= emitted <= 8 * codec.params.source_bytes // 1.5


def test_payload_roundtrip_uniform():
    codec = make_codec(UniformModel())
    payload = bytes((i * 7) & 0xFF for i in range(88))
    dna = codec.encode_payload(payload, nonce=1234)
    B = codec.params.block_dna_len
    assert len(dna) % B == 0
    res = codec.decode_payload(dna)
    assert res.preamble_ok and res.params_ok
    assert res.payload == payload
    assert res.nonce == 1234
    assert res.block_recovery_rate == 1.0


def test_payload_roundtrip_markov():
    rng = random.Random(3)
    seq = "".join(rng.choice("ACGT") for _ in range(20000))
    model = MarkovModel(seq, order=6)
    codec = make_codec(model)
    payload = bytes(rng.randrange(256) for _ in range(150))
    res = codec.decode_payload(codec.encode_payload(payload, nonce=9))
    assert res.preamble_ok and res.payload == payload


def test_multi_block_boundaries():
    codec = make_codec(UniformModel(), P=32)
    payload = bytes(range(88))
    dna = codec.encode_payload(payload)
    B = codec.params.block_dna_len
    n = len(dna) // B
    assert n == 1 + 3  # preamble + 三个 32-byte chunk
    assert set(codec.decode_payload(dna).block_ids[:n]) == {P3_PREAMBLE_ID, 0, 1, 2}


def test_block_isolation_heavy_corruption():
    codec = make_codec(UniformModel(), P=32)
    payload = bytes((i * 5 + 1) & 0xFF for i in range(88))
    dna = codec.encode_payload(payload)
    B = codec.params.block_dna_len
    corrupted = dna[:2 * B] + "A" * B + dna[3 * B:]  # 抹掉 data block 0
    res = codec.decode_payload(corrupted)
    assert res.preamble_ok
    assert res.block_status[2] != "ok"
    # block index 2 是 data block id 1；id 0 和 2 保持完好
    assert res.block_payloads.get(0) == payload[0:32]
    assert res.block_payloads.get(1) is None
    assert res.block_payloads.get(2) == payload[64:88]


def test_outer_ecc_corrects_substitutions():
    rng = random.Random(4)
    codec = make_codec(UniformModel(), P=32, e_out=16)
    payload = bytes(rng.randrange(256) for _ in range(88))
    dna = codec.encode_payload(payload, nonce=77)
    B = codec.params.block_dna_len
    total_blocks = len(dna) // B
    chars = list(dna)
    t = 16 // 2
    for blk in range(total_blocks):
        base = blk * B
        for _ in range(t):
            pos = base + rng.randrange(B)
            old = chars[pos]
            new = old
            while new == old:
                new = rng.choice(BASES)
            chars[pos] = new
    res = codec.decode_payload("".join(chars))
    assert res.preamble_ok
    assert res.block_recovery_rate == 1.0
    assert res.payload == payload
    assert res.nonce == 77


def test_no_outer_ecc_fails_under_same_noise():
    rng = random.Random(4)
    codec = make_codec(UniformModel(), P=32, e_out=0)
    payload = bytes(rng.randrange(256) for _ in range(88))
    dna = codec.encode_payload(payload)
    B = codec.params.block_dna_len
    chars = list(dna)
    # 每个 block 一个替换
    for blk in range(len(dna) // B):
        pos = blk * B + rng.randrange(B)
        old = chars[pos]
        while chars[pos] == old:
            chars[pos] = rng.choice(BASES)
    res = codec.decode_payload("".join(chars))
    assert res.block_recovery_rate < 1.0


def test_illegal_base_is_flagged_not_raised():
    codec = make_codec(UniformModel())
    dna = codec.encode_payload(bytes(range(88)))
    bad = dna[:10] + "N" + dna[11:]
    res = codec.decode_payload(bad)
    assert res.block_status[0] in ("illegal_base", "ecc", "range_decode", "crc")


def test_truncated_flagged():
    codec = make_codec(UniformModel())
    dna = codec.encode_payload(bytes(range(88)))
    res = codec.decode_payload(dna[:-4])
    assert res.truncated


def test_wrong_version_flagged():
    encoder = make_codec(UniformModel(), version=3)
    dna = encoder.encode_payload(bytes(range(88)))
    decoder = make_codec(UniformModel(), version=4)
    res = decoder.decode_payload(dna)
    # block 可以解码，但 preamble version 检查失败
    assert not res.preamble_ok


def test_inner_ecc_roundtrip():
    codec = make_codec(UniformModel(), P=32, e_in=16)
    payload = bytes(range(88))
    res = codec.decode_payload(codec.encode_payload(payload, nonce=5))
    assert res.preamble_ok and res.payload == payload


def test_shortened_rs_corrects_expected_errors():
    rng = random.Random(5)
    data = bytes(rng.randrange(256) for _ in range(200))
    code = rs_short_encode(data, 16)
    for t in range(0, 9):
        bad = bytearray(code)
        for p in rng.sample(range(len(bad)), t):
            bad[p] ^= rng.randrange(1, 256)
        ok, msg = rs_short_decode(bytes(bad), 16)
        assert ok and msg == data


def test_salt_randomizes_block_starts_and_roundtrips():
    model = UniformModel()
    codec = BlockCodec3(model, P3Params(32, 512, 0, 0, salt_bytes=6))
    payload = bytes(range(88))
    a = codec.encode_payload(payload, nonce=1)
    b = codec.encode_payload(payload, nonce=2)
    B = codec.params.block_dna_len
    # 第一个 block（preamble）的起始在不同 nonce 下不同
    assert a[:12] != b[:12]
    for i, dna in ((1, a), (2, b)):
        res = codec.decode_payload(dna)
        assert res.preamble_ok and res.payload == payload and res.nonce == i


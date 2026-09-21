"""MVP4 P4 protocol 测试：model-coded ECC、isolation 与 failure classes。"""
from __future__ import annotations

import random
import types

import pytest
import torch

from dna_mvp.baselines import BASES, MarkovModel, UniformModel
from dna_mvp.protocol3 import BlockDecodeError
from dna_mvp.protocol4 import (
    P4_DEFAULT_TOTAL,
    Codec4Error,
    P3_PREAMBLE_ID,
    P4Params,
    BlockCodec4,
    bases_to_bytes,
    bytes_to_bases,
)
from dna_mvp.protocol4_batched import BatchedBlockCodec4
from dna_mvp.softconstraint import SoftConstraintConfig


def make(model=None, P=32, L=512, e_out=0, e_in=0, *, modeled=None, plen=0,
         salt=0, total=P4_DEFAULT_TOTAL, version=4):
    if modeled is None:
        modeled = e_out > 0
    params = P4Params(block_payload_bytes=P, dna_block_len=L, ecc_outer=e_out,
                      ecc_inner=e_in, salt_bytes=salt, parity_modeled=modeled,
                      parity_dna_len=plen, total=total, version=version)
    return BlockCodec4(model or UniformModel(), params)


# ---- 参数校验 -------------------------------------------------
def test_params_validation():
    with pytest.raises(Codec4Error):
        P4Params(block_payload_bytes=8, dna_block_len=512)  # 太小，无法容纳 preamble
    with pytest.raises(Codec4Error):
        P4Params(block_payload_bytes=32, dna_block_len=510)  # 不是 4 的倍数
    with pytest.raises(Codec4Error):
        P4Params(block_payload_bytes=32, dna_block_len=512, ecc_outer=200)  # 128+200>255
    # modeled parity 需要显式长度
    with pytest.raises(Codec4Error):
        P4Params(block_payload_bytes=32, dna_block_len=512, ecc_outer=8,
                 parity_modeled=True, parity_dna_len=0)
    # ecc_outer=0 禁止 parity 区域
    with pytest.raises(Codec4Error):
        P4Params(block_payload_bytes=32, dna_block_len=512, parity_dna_len=16)
    # raw parity 自动填充 4*ecc_outer
    p = P4Params(block_payload_bytes=32, dna_block_len=512, ecc_outer=8,
                 parity_modeled=False)
    assert p.parity_dna_len == 32
    assert p.block_dna_len == 512 + 32
    assert p.total == 256


def test_default_total_is_portable_256():
    p = P4Params(block_payload_bytes=32, dna_block_len=512)
    assert p.total == 256
    assert P4_DEFAULT_TOTAL == 256


# ---- 数据区域 ----------------------------------------------------------
def test_data_region_roundtrip_uniform():
    rng = random.Random(1)
    codec = make(UniformModel())
    for _ in range(40):
        src = bytes(rng.randrange(256) for _ in range(codec.params.source_bytes))
        dna = codec.encode_source(src)
        assert len(dna) == codec.params.dna_block_len
        assert codec.decode_source(dna) == src


# ---- payload 往返测试 --------------------------------------------------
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


def test_payload_roundtrip_modeled_parity_uniform():
    codec = make(UniformModel(), e_out=16, modeled=True, plen=96)
    payload = bytes((i * 13 + 1) & 0xFF for i in range(88))
    res = codec.decode_payload(codec.encode_payload(payload, nonce=7))
    assert res.preamble_ok and res.payload == payload and res.nonce == 7


def test_payload_roundtrip_modeled_parity_markov():
    rng = random.Random(3)
    seq = "".join(rng.choice(BASES) for _ in range(20000))
    codec = make(MarkovModel(seq, order=6), e_out=16, modeled=True, plen=96)
    payload = bytes(rng.randrange(256) for _ in range(150))
    res = codec.decode_payload(codec.encode_payload(payload, nonce=9))
    assert res.preamble_ok and res.payload == payload


def test_modeled_parity_region_is_not_raw_2bit():
    """ECC 区域必须经过模型，而不是 raw 2-bit map。"""
    rng = random.Random(11)
    seq = "".join("A" if rng.random() < 0.7 else rng.choice("CGT") for _ in range(8000))
    model = MarkovModel(seq, order=6)  # 中等程度 A-biased
    codec = make(model, e_out=8, modeled=True, plen=128)
    payload = bytes(range(88))
    dna = codec.encode_payload(payload, nonce=1)
    P = codec.params.dna_block_len
    parity = dna[P:]  # 第一个 block 的 parity 区域
    raw = bytes_to_bases(bases_to_bytes(dna[P:P + 32]))
    # 同样字节的 raw 2-bit 映射并非模型会输出的结果
    assert parity != raw
    # 模型偏向 A，因此 modeled parity 区域中 A 占比较高
    assert parity.count("A") > len(parity) * 0.3


# ---- ECC 鲁棒性 -------------------------------------------------------
def test_modeled_parity_corrects_data_substitutions():
    rng = random.Random(4)
    seq = "".join(rng.choice(BASES) for _ in range(20000))
    codec = make(MarkovModel(seq, order=6), e_out=16, modeled=True, plen=96)
    payload = bytes(rng.randrange(256) for _ in range(88))
    dna = codec.encode_payload(payload, nonce=77)
    B = codec.params.block_dna_len
    L = codec.params.dna_block_len
    chars = list(dna)
    t = 16 // 2  # 每个 block 可纠正的 byte errors
    for blk in range(len(dna) // B):
        base = blk * B
        for _ in range(t):
            pos = base + rng.randrange(L)  # 只命中 data region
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


# ---- 隔离 / 分帧 --------------------------------------------------
def test_multi_block_boundaries():
    codec = make(UniformModel(), P=32)
    dna = codec.encode_payload(bytes(range(88)))
    B = codec.params.block_dna_len
    n = len(dna) // B
    assert n == 1 + 3
    res = codec.decode_payload(dna)
    assert set(res.block_ids[:n]) == {P3_PREAMBLE_ID, 0, 1, 2}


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
    assert codec.decode_payload(dna[:-4]).truncated


def test_wrong_version_flagged():
    enc = make(UniformModel(), version=4)
    dec = make(UniformModel(), version=5)
    dna = enc.encode_payload(bytes(range(88)))
    assert not dec.decode_payload(dna).preamble_ok


def test_salt_randomizes_block_starts():
    model = UniformModel()
    params = P4Params(block_payload_bytes=32, dna_block_len=512, salt_bytes=6)
    codec = BlockCodec4(model, params)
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


def _batched(p):
    return BatchedBlockCodec4(MockLM(), p, constraint=SoftConstraintConfig(), device="cpu")


def test_batched_roundtrip_modeled_parity():
    p = P4Params(block_payload_bytes=32, dna_block_len=512, ecc_outer=16,
                 salt_bytes=4, parity_modeled=True, parity_dna_len=128, total=256)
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


def test_batched_block_isolation():
    p = P4Params(block_payload_bytes=32, dna_block_len=512, ecc_outer=16,
                 salt_bytes=4, parity_modeled=True, parity_dna_len=128, total=256)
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

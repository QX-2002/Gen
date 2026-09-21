"""batched P3 block codec 的测试（mock LM，CPU）。"""
from __future__ import annotations

import types

import pytest
import torch

from dna_mvp.protocol3 import P3Params
from dna_mvp.protocol3_batched import BatchedBlockCodec3
from dna_mvp.softconstraint import SoftConstraintConfig


class MockLM(torch.nn.Module):
    """仅依赖最后一个 token 的确定性 next-base logits。"""

    def __init__(self, vocab=8, context_length=512):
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


def make(params=None):
    p = params or P3Params(32, 512, 0, 0, salt_bytes=4)
    return BatchedBlockCodec3(MockLM(), p, constraint=SoftConstraintConfig(), device="cpu"), p


def test_batched_roundtrip():
    codec, p = make()
    payloads = [bytes(((i * 37 + j * 11) & 0xFF) for j in range(80 + i)) for i in range(5)]
    nonces = [100 + i for i in range(5)]
    dnas = codec.encode_payloads(payloads, nonces)
    assert len(dnas) == 5
    results = codec.decode_payloads(dnas)
    for i, res in enumerate(results):
        assert res.preamble_ok and res.params_ok
        assert res.payload == payloads[i], (i, len(res.payload), len(payloads[i]))
        assert res.nonce == nonces[i]
        assert res.block_recovery_rate == 1.0


def test_batched_block_isolation():
    codec, p = make()
    payloads = [bytes((i + j) & 0xFF for j in range(88)) for i in range(3)]
    dnas = codec.encode_payloads(payloads, [1, 2, 3])
    B = p.block_dna_len
    # 抹掉 payload 1 的第一个数据块（block index 1）
    bad = dnas[1]
    dnas[1] = bad[:B] + "A" * B + bad[2 * B:]
    results = codec.decode_payloads(dnas)
    assert results[0].payload == payloads[0]
    assert results[2].payload == payloads[2]
    assert results[1].block_status[1] != "ok"


def test_single_sequence_portable_roundtrip():
    """portable path 是使用同一模型进行单序列 encode + decode。"""
    import math

    from dna_mvp.protocol3 import BlockCodec3

    class SingleModel:
        def __init__(self, m):
            self.m = m

        def probabilities(self, context):
            tok = 0 if not context else {"A": 1, "C": 2, "G": 3, "T": 4}[context[-1]]
            full, _ = self.m(torch.tensor([[tok]]))
            vals = full[0, 0, 1:5].tolist()
            ex = [math.exp(v - max(vals)) for v in vals]
            s = sum(ex)
            return {b: e / s for b, e in zip("ACGT", ex)}

    params = P3Params(32, 512, 0, 0, salt_bytes=4, total=256)
    enc = BlockCodec3(SingleModel(MockLM()), params)
    dec = BlockCodec3(SingleModel(MockLM()), params)
    for i in range(4):
        payload = bytes((i * 13 + j) & 0xFF for j in range(88))
        dna = enc.encode_payload(payload, nonce=i)
        res = dec.decode_payload(dna)
        assert res.preamble_ok and res.params_ok and res.payload == payload

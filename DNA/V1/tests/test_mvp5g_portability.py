"""MVP5-G 可移植性：total=256 必须在 CPU/GPU 和不同 batch 形状下一致。"""
from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch

from dna_mvp.mvp5g_codec import (
    BatchedBlockCodec5,
    BlockCodec5,
    P5GParams,
)

LM_CHECKPOINT = Path("artifacts/checkpoints/dna_lm_full_ft/best.pt")
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(),
                                   reason="GPU portability requires CUDA")
requires_lm = pytest.mark.skipif(not LM_CHECKPOINT.is_file(),
                                 reason="DNA LM checkpoint not available")


def _params(ecc=0, total=256, modeled=False, plen=0):
    return P5GParams(block_payload_bytes=32, dna_block_len=512, ecc_outer=ecc,
                     salt_bytes=6, parity_modeled=modeled, parity_dna_len=plen,
                     total=total)


@pytest.mark.slow
@requires_cuda
@requires_lm
def test_total256_cpu_gpu_identical():
    from dna_mvp.dna_lm import DNA_LM, DNALMScorer
    lm_cpu = DNA_LM.load_checkpoint(str(LM_CHECKPOINT), map_location="cpu").eval()
    lm_gpu = DNA_LM.load_checkpoint(str(LM_CHECKPOINT), map_location="cpu").to("cuda:0").eval()
    params = _params()
    payload = bytes((i * 7 + 3) & 0xFF for i in range(64))
    dna_cpu = BlockCodec5(DNALMScorer(lm_cpu, device="cpu"), params).encode_payload(payload, nonce=1)
    dna_gpu = BlockCodec5(DNALMScorer(lm_gpu, device="cuda:0"), params).encode_payload(payload, nonce=1)
    assert dna_cpu == dna_gpu


@pytest.mark.slow
@requires_cuda
@requires_lm
def test_total256_batched_fixed_pad_matches_single():
    from dna_mvp.dna_lm import DNA_LM, DNALMScorer
    lm = DNA_LM.load_checkpoint(str(LM_CHECKPOINT), map_location="cpu").to("cuda:0").eval()
    scorer = DNALMScorer(lm, device="cuda:0")
    params = _params()
    payloads = [bytes((i * 11 + j) & 0xFF for j in range(64)) for i in range(4)]
    single = [BlockCodec5(scorer, params).encode_payload(p, nonce=i) for i, p in enumerate(payloads)]
    batched = BatchedBlockCodec5(lm, params, device="cuda:0", batch_pad=16)
    many = batched.encode_payloads(payloads, list(range(len(payloads))))
    assert many == single


@pytest.mark.slow
@requires_cuda
@requires_lm
def test_modeled_parity_total256_batched_matches_single():
    from dna_mvp.dna_lm import DNA_LM, DNALMScorer
    lm = DNA_LM.load_checkpoint(str(LM_CHECKPOINT), map_location="cpu").to("cuda:0").eval()
    scorer = DNALMScorer(lm, device="cuda:0")
    params = _params(ecc=16, modeled=True, plen=128)
    payloads = [bytes((i * 13 + j) & 0xFF for j in range(64)) for i in range(3)]
    single = [BlockCodec5(scorer, params).encode_payload(p, nonce=i) for i, p in enumerate(payloads)]
    batched = BatchedBlockCodec5(lm, params, device="cuda:0", batch_pad=16)
    many = batched.encode_payloads(payloads, list(range(len(payloads))))
    assert many == single

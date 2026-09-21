"""MVP5-G-P adapter 测试（无网络，无预训练下载）。"""
from __future__ import annotations

import types

import pytest
import torch

from dna_mvp.dna_lm import BASE_TO_ID, DNALMScorer
from dna_mvp.mvp5g_codec import BatchedBlockCodec5, BlockCodec5, P5GParams
from dna_mvp.mvp5gp_models import CANDIDATES, HFDNAAdapter, infer_base_ids


class MockDNAHF(torch.nn.Module):
    """基于 16 宽 vocab 的确定性字符级 causal 模型。"""

    def __init__(self, vocab: int = 16):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, 6)
        self.head = torch.nn.Linear(6, vocab, bias=False)
        self.config = types.SimpleNamespace(use_cache=True)
        torch.manual_seed(0)

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        x = self.emb(input_ids)
        # 一个弱依赖 context 的状态，使 prefix 顺序有意义
        x = x + 0.01 * torch.cumsum(x, dim=1)
        logits = self.head(x)
        return types.SimpleNamespace(logits=logits, past_key_values=None)


def make_adapter(base_ids=(7, 8, 9, 10), native: bool = False) -> HFDNAAdapter:
    return HFDNAAdapter(MockDNAHF(), list(base_ids), 2048, bos_id=2, pad_id=4,
                        native_cache=native)


def test_id_map_maps_dna_vocab_to_hf_vocab():
    a = make_adapter((7, 8, 9, 10))
    got = a.id_map[[0, 1, 4, 5, 6, 7]].tolist()
    assert got == [4, 2, 7, 8, 9, 10]


def test_wrap_places_four_base_logits_in_columns_4_to_7():
    a = make_adapter()
    base = torch.arange(4 * 3, dtype=torch.float32).reshape(1, 3, 4)
    out = a._wrap(base)
    assert out.shape == (1, 3, 9)
    assert torch.equal(out[..., 4:8], base)
    assert float(out[..., :4].abs().sum()) == 0.0


def test_incremental_cache_matches_full_forward():
    a = make_adapter()
    seq = "ACGTACGTAA"
    ids = torch.tensor([[BASE_TO_ID[c] for c in seq]])
    full = a(ids)[0, :, 4:8]
    cache = None
    inc = []
    for t in range(ids.shape[1]):
        logits, cache = a(ids[:, t:t + 1], cache=cache, use_cache=True)
        inc.append(logits[0, -1, 4:8])
    inc = torch.stack(inc)
    assert torch.allclose(full, inc, atol=1e-6)


def test_adapter_bit_exact_roundtrip_single_and_batched():
    a = make_adapter()
    params = P5GParams(block_payload_bytes=27, dna_block_len=512, ecc_outer=16, total=256)
    payload = bytes((i * 5 + 3) & 0xFF for i in range(64))
    scorer = DNALMScorer(a, temperature=1.0, device="cpu")
    single = BlockCodec5(scorer, params, pad_mode="cycle")
    dna1 = single.encode_payload(payload, nonce=7)
    assert single.decode_payload(dna1).payload == payload
    batched = BatchedBlockCodec5(a, params, device="cpu", batch_pad=4, pad_mode="cycle")
    dnas = batched.encode_payloads([payload] * 2, [7, 8])
    res = batched.decode_payloads(dnas)
    assert all(r.payload == payload for r in res)
    assert dnas[0] == dna1


def test_registry_marks_masked_models_evaluator_only():
    assert CANDIDATES["hyenadna_medium_160k"].role == "causal"
    assert CANDIDATES["marin_dna_exp135"].role == "causal"
    assert CANDIDATES["nucleotide_transformer_500m"].role == "masked"
    assert CANDIDATES["dnabert2_117m"].role == "masked"


def test_infer_base_ids_from_character_tokenizer():
    class Tok:
        unk_token_id = 6
        table = {"A": 7, "C": 8, "G": 9, "T": 10}

        def convert_tokens_to_ids(self, tok):
            return self.table.get(tok, self.unk_token_id)

    assert infer_base_ids(Tok()) == (7, 8, 9, 10)

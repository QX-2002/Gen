import random
import tempfile
from pathlib import Path

import pytest
import torch

from dna_mvp.dna_lm import (BASE_TO_ID, BOS, DNA_LM, DNA_LMConfig, DNALMScorer,
                            decode_ids, encode_bases)


@pytest.fixture(scope="module")
def tiny_lm():
    torch.manual_seed(0)
    cfg = DNA_LMConfig(num_layers=2, hidden_size=32, num_attention_heads=4,
                       intermediate_size=64, context_length=64, dropout=0.0)
    return DNA_LM(cfg).eval()


def test_tokenizer_roundtrip():
    assert decode_ids(encode_bases("ACGT")) == "ACGT"
    with pytest.raises(ValueError):
        encode_bases("ACX")


def test_causal_mask_does_not_leak_future(tiny_lm):
    x = torch.tensor([[4, 5, 6, 7, 8, 4, 5]])
    with torch.no_grad():
        a = tiny_lm(x)
    x2 = x.clone()
    x2[0, 4:] = torch.tensor([7, 8, 4])
    with torch.no_grad():
        b = tiny_lm(x2)
    assert torch.allclose(a[0, :4], b[0, :4], atol=1e-6)


def test_checkpoint_roundtrip(tiny_lm, tmp_path):
    path = tmp_path / "lm.pt"
    tiny_lm.save_checkpoint(path)
    loaded = DNA_LM.load_checkpoint(path).eval()
    x = torch.tensor([[4, 5, 6]])
    with torch.no_grad():
        assert torch.allclose(tiny_lm(x), loaded(x), atol=1e-6)


def test_streaming_scorer_matches_full_forward(tiny_lm):
    scorer = DNALMScorer(tiny_lm, context_window=64)
    context = ""
    rng = random.Random(0)
    for _ in range(12):
        probs = scorer.probabilities(context)
        prompt = encode_bases(context) if context else [BOS]
        with torch.no_grad():
            row = tiny_lm(torch.tensor([prompt]))[0, -1]
        base_logits = torch.tensor([float(row[BASE_TO_ID[b]]) for b in "ACGT"])
        expected = torch.softmax(base_logits, dim=-1)
        for i, base in enumerate("ACGT"):
            assert abs(probs[base] - float(expected[i])) < 1e-5
        context += rng.choice("ACGT")


def test_scorer_rebuild_and_truncate(tiny_lm):
    scorer = DNALMScorer(tiny_lm, context_window=8)
    first = scorer.probabilities("ACGTACGT")
    scorer.reset()
    assert scorer.probabilities("ACGTACGT") == first
    assert abs(sum(scorer.probabilities("ACGT" * 20).values()) - 1.0) < 1e-9

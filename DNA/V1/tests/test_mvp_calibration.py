import random

import torch

from dna_mvp.calibration import DinucleotideBias, fit_dinucleotide_bias
from dna_mvp.dna_lm import DNA_LM, DNA_LMConfig


def test_fit_adjust_and_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = DNA_LM(DNA_LMConfig(num_layers=1, hidden_size=16, num_attention_heads=2,
                                intermediate_size=32, context_length=64, dropout=0.0)).eval()
    rng = random.Random(0)
    sequence = "".join(rng.choices("ACGT", weights=[1, 1, 1, 3], k=500))
    bias = fit_dinucleotide_bias(sequence, model, sample_bases=5000, window=64,
                                 batch_size=4, device="cpu")
    assert set(bias.bias) == set("ACGT")
    adjusted = bias.adjust([0.0, 0.0, 0.0, 0.0], "A")
    assert len(adjusted) == 4 and all(isinstance(x, float) for x in adjusted)
    meta = bias.metadata()
    assert "hash" in meta
    path = tmp_path / "calib.json"
    bias.save(path)
    loaded = DinucleotideBias.load(path)
    assert loaded.bias == bias.bias
    assert loaded.metadata()["hash"] == meta["hash"]


def test_uniform_default_bias_is_noop():
    bias = DinucleotideBias()
    assert bias.adjust([1.0, 2.0, 3.0, 4.0], "") == [1.0, 2.0, 3.0, 4.0]

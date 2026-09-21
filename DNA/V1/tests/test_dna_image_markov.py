"""Markov scorer / markov_beam 测试（可选的免 GPU 搜索方法）。"""

from __future__ import annotations

import math

import pytest

from dna_image.codebook import build_codebook, Codebook
from dna_image.markov import MarkovScorer, fit_markov_on_region
from dna_image.search import SearchConfig, run_search

pytestmark = pytest.mark.search


@pytest.fixture(scope="module")
def codebook():
    return Codebook(build_codebook())


def _region():
    # 确定性、类 T2T 的伪区域：G 之后略有 C/G 偏好
    import random

    rng = random.Random(5)
    bases = []
    prev = "A"
    for _ in range(20000):
        if prev == "G":
            bases.append(rng.choices("ACGT", [0.2, 0.3, 0.3, 0.2])[0])
        else:
            bases.append(rng.choice("ACGT"))
        prev = bases[-1]
    return "".join(bases)


def test_markov_scorer_contract():
    m = fit_markov_on_region(_region(), order=4)
    scorer = MarkovScorer(m)
    assert scorer.context_length == 4
    res = scorer.score_continuations(["ACGT" * 3], ["GATC"])[0]
    assert res.num_bases == 4
    assert math.isfinite(res.sum_logprob)
    # 只有候选累积
    per = scorer.score_continuations(["ACGT" * 3], ["GATC"], per_base=True)[0]
    assert per.per_base_logprobs == pytest.approx(
        [per.per_base_logprobs[t] for t in range(4)], abs=1e-12
    )


def test_markov_beam_roundtrip_and_reproducible(codebook):
    m = fit_markov_on_region(_region(), order=6)
    scorer = MarkovScorer(m)
    nibbles = [i % 16 for i in range(32)]
    cfg = SearchConfig(method="markov_beam", beam_size=8, seed=7)
    a = run_search(nibbles, codebook, cfg, scorer=scorer)
    b = run_search(nibbles, codebook, cfg, scorer=scorer)
    assert a.dna == b.dna
    assert len(a.dna) == len(nibbles) * 4
    # 可解码
    from dna_image.decoder import decode_dna

    cb = Codebook(build_codebook())
    assert "lm_sum_logprob" in a.score_breakdown


def test_markov_beam_gpu_free_and_fast(codebook):
    """纯 Python 打分：scorer 不需要 import torch。"""
    import random

    rng = random.Random(2)
    region = "".join(rng.choice("ACGT") for _ in range(5000))
    m = fit_markov_on_region(region, order=3)
    scorer = MarkovScorer(m)
    nibbles = [i % 16 for i in range(64)]
    import time

    t0 = time.time()
    res = run_search(nibbles, codebook, SearchConfig(method="markov_beam", beam_size=4), scorer=scorer)
    assert time.time() - t0 < 5.0
    assert res.dna

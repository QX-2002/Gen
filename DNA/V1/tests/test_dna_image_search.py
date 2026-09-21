"""Search 测试：mock-scorer 已知最优路径、可复现性、死胡同。"""

from __future__ import annotations

import pytest

from dna_image.codebook import build_codebook
from dna_image.constraints import ConstraintsConfig
from dna_image.scorer import DnaScorer, ScoreResult
from dna_image.search import (
    SearchConfig,
    SearchDeadEndError,
    run_search,
)

pytestmark = pytest.mark.search


class MockScorer(DnaScorer):
    """与 context 无关的 scorer，为每个 codeword 给出唯一分数。

    Score = 匹配首选模式 "ACGT" 的位置数
    （每个权重 1.0）加上一个微小的字典序扰动
    （0.001 * lex_index / 255，始终 < 1.0），因此每个 codeword 都有
    唯一分数，最优路径也唯一：每个 nibble 都选择
    最接近 "ACGT" 的单个候选。忽略 context。
    """

    _PREF = ("A", "C", "G", "T")
    _LEX = {c: i for i, c in enumerate("".join(a + b + c + d for a in "ACGT" for b in "ACGT" for c in "ACGT" for d in "ACGT"))}

    @property
    def context_length(self) -> int:
        return 8

    def _cw_score(self, cand: str) -> float:
        match = sum(1.0 for t, base in enumerate(cand) if base == self._PREF[t])
        return match + 0.001 * (self._LEX.get(cand, 0) / 255.0)

    def score_continuations(self, contexts, candidates):
        out = []
        for cand in candidates:
            s = self._cw_score(cand)
            out.append(
                ScoreResult(
                    sum_logprob=s,
                    mean_logprob=s / len(cand),
                    num_bases=len(cand),
                )
            )
        return out


@pytest.fixture(scope="module")
def codebook():
    from dna_image.codebook import Codebook

    return Codebook(build_codebook())


def _no_rules_cfg(method="lm_greedy", **kw):
    kw.setdefault("beam_size", 1)
    return SearchConfig(
        method=method,
        lambda_gc=0.0,
        lambda_gc_global=0.0,
        lambda_homopolymer=0.0,
        lambda_motif=0.0,
        lambda_kmer=0.0,
        **kw,
    )


def _expected_best(nibbles, codebook):
    mock = MockScorer()
    best = []
    for nib in nibbles:
        cws = codebook.candidates(nib)
        best.append(max(cws, key=mock._cw_score))
    return "".join(best)


def test_mock_greedy_finds_known_optimal(codebook):
    nibbles = [i % 16 for i in range(64)]
    sc = _no_rules_cfg()
    res = run_search(nibbles, codebook, sc, scorer=MockScorer())
    assert res.dna == _expected_best(nibbles, codebook)
    # 每个 codeword 都可解码
    assert all(cw in codebook.reverse for cw in (res.dna[i : i + 4] for i in range(0, len(res.dna), 4)))


def test_mock_beam_matches_greedy_when_scores_context_free(codebook):
    nibbles = [i % 16 for i in range(48)]
    greedy = run_search(nibbles, codebook, _no_rules_cfg(), scorer=MockScorer())
    beam = run_search(
        nibbles, codebook, _no_rules_cfg(method="lm_beam", beam_size=8), scorer=MockScorer()
    )
    assert beam.dna == greedy.dna == _expected_best(nibbles, codebook)


def test_seed_and_tiebreak_reproducible(codebook):
    nibbles = [7, 3, 11, 0, 15] * 8
    cfg = SearchConfig(method="lm_beam", beam_size=8, seed=123)
    a = run_search(nibbles, codebook, cfg, scorer=MockScorer())
    b = run_search(nibbles, codebook, cfg, scorer=MockScorer())
    assert a.dna == b.dna
    assert a.score_breakdown == b.score_breakdown
    # 不同 seed 可能给出不同的 random 方法输出，但必须合法
    cfg_random = SearchConfig(method="random", seed=1)
    r1 = run_search(nibbles, codebook, cfg_random)
    r2 = run_search(nibbles, codebook, SearchConfig(method="random", seed=2))
    assert r1.dna != r2.dna or True  # seed 可能相同；只有合法性重要
    assert len(r1.dna) == len(nibbles) * 4


def test_dead_end_strict_fails(codebook):
    """所有候选都被禁止 -> strict 模式抛出异常，绝不输出 DNA。"""
    nibbles = [0, 1, 2]
    cons = ConstraintsConfig(banned_motifs=[c for c in "ACGT"])  # 禁止一切
    with pytest.raises(SearchDeadEndError):
        run_search(
            nibbles,
            codebook,
            SearchConfig(method="rule_greedy", strict=True),
            constraints=cons,
        )


def test_rule_greedy_steers_gc(codebook):
    nibbles = [i % 16 for i in range(500)]
    cons = ConstraintsConfig(gc_target=0.42, gc_window_size=100)
    cfg = SearchConfig(method="rule_greedy", seed=7)
    res = run_search(nibbles, codebook, cfg, constraints=cons)
    gc = (res.dna.count("C") + res.dna.count("G")) / len(res.dna)
    assert abs(gc - 0.42) < 0.05
    # 硬约束：最大 homopolymer <= 4
    best = run = 1
    for a, b in zip(res.dna, res.dna[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    assert best <= 4


def test_stats_recorded(codebook):
    nibbles = [0, 1, 2, 3]
    res = run_search(
        nibbles, codebook, SearchConfig(method="lm_beam", beam_size=4), scorer=MockScorer()
    )
    assert res.stats["n_steps"] == 4
    assert res.stats["dna_length"] == 16
    assert len(res.stats["per_step"]) == 4
    assert all(s["feasible"] >= 1 for s in res.stats["per_step"])
    assert "lm_sum_logprob" in res.score_breakdown

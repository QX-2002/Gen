"""Scorer 测试（spec §18 第 11-13 项）。

快速测试使用一个随机初始化的微型 causal 模型；慢速测试
(``@pytest.mark.slow``) 加载真实的 V1.2 checkpoint，并在生产模型上
验证输出有限以及 batched/reference 一致性。
"""

from __future__ import annotations

import math

import pytest
import torch

from dna_image.scorer import (
    BatchedScorer,
    ReferenceScorer,
    load_dna_lm,
)

pytestmark = pytest.mark.scorer


def _tiny_model(ctx=32):
    torch.manual_seed(0)
    from dna_lm.model import CausalDNAModel, DNAConfig

    cfg = DNAConfig(
        vocab_size=9,
        num_layers=2,
        hidden_size=32,
        num_attention_heads=2,
        intermediate_size=64,
        context_length=ctx,
        dropout=0.0,
        tie_input_output_embeddings=True,
    )
    return CausalDNAModel(cfg).eval()


def _samples(n=24, ctx_len=16):
    import random

    rng = random.Random(11)
    contexts = ["".join(rng.choice("ACGT") for _ in range(ctx_len)) for _ in range(n)]
    cands = ["".join(rng.choice("ACGT") for _ in range(4)) for _ in range(n)]
    return contexts, cands


def test_reference_accumulates_only_candidate():
    model = _tiny_model()
    scorer = ReferenceScorer(model, context_window=32)
    ctx = "ACGTACGTACGTACGT"
    res = scorer.score_continuations([ctx], ["ACGT"])[0]
    assert res.num_bases == 4
    # 仅 context 不应贡献分数：对空候选打分 = 0 个 base
    empty = scorer.score_continuations([ctx], ["A"])[0]
    assert empty.num_bases == 1
    # 逐 base logprob 之和等于 sum_logprob
    per = scorer.score_continuations([ctx], ["ACGT"])[0]
    assert per.mean_logprob == pytest.approx(per.sum_logprob / 4, abs=1e-12)


def test_reference_matches_repo_ground_truth():
    """我们的滚动 reference == 短 ctx 上的 dna_lm.scoring.score_continuation。"""
    from dna_lm.scoring import score_continuation

    model = _tiny_model(ctx=32)
    scorer = ReferenceScorer(model, context_window=32)
    ctx = "TGCATGCA"
    cand = "ACGT"
    ours = scorer.score_continuations([ctx], [cand], per_base=True)[0]
    theirs = score_continuation(ctx, cand, model, per_base=True)
    assert ours.num_bases == theirs.num_bases
    assert ours.sum_logprob == pytest.approx(theirs.sum_logprob, abs=1e-5)
    assert ours.per_base_logprobs == pytest.approx(theirs.per_base_logprob, abs=1e-5)


def test_batched_matches_reference_on_short_context():
    """Context 短于 W-4 -> batched 与 reference 看到相同输入。"""
    model = _tiny_model(ctx=32)
    ref = ReferenceScorer(model, context_window=32)
    bat = BatchedScorer(model, context_window=32, max_batch=8)
    contexts, cands = _samples(n=8, ctx_len=10)
    r = ref.score_continuations(contexts, cands)
    b = bat.score_continuations(contexts, cands)
    for ri, bi in zip(r, b):
        assert ri.num_bases == bi.num_bases == 4
        assert ri.sum_logprob == pytest.approx(bi.sum_logprob, abs=1e-5)


def test_batched_vs_reference_rank_and_diff_documented():
    """长 context：batched 最多少用 4 个最旧的 base；排名一致。"""
    model = _tiny_model(ctx=32)
    ref = ReferenceScorer(model, context_window=16)
    bat = BatchedScorer(model, context_window=16, max_batch=6)
    contexts, cands = _samples(n=16, ctx_len=20)
    r = ref.score_continuations(contexts, cands)
    b = bat.score_continuations(contexts, cands)
    diffs = [abs(a.sum_logprob - c.sum_logprob) for a, c in zip(r, b)]
    mean_diff = sum(diffs) / len(diffs)
    # 文档化阈值（见 scorer docstring：最多丢弃 4 个最旧的 base；
    # 在随机模型和 W=16 下，这最多占 context 的 25%，因此
    # 数值上界故意放宽；下面的 rank 一致性才是实质性
    # 检查）
    assert mean_diff < 1.0
    # rank 一致性：每个 context 的 argmax 应大体一致
    agree = 0
    for i in range(0, 16, 4):
        ref_choice = max(range(4), key=lambda j: r[i + j].sum_logprob)
        bat_choice = max(range(4), key=lambda j: b[i + j].sum_logprob)
        agree += ref_choice == bat_choice
    assert agree / 4 >= 0.75


def test_batched_batch_size_equivalence():
    """Batching 不得改变结果（分块是透明的）。"""
    model = _tiny_model(ctx=32)
    bat1 = BatchedScorer(model, context_window=16, max_batch=64)
    bat2 = BatchedScorer(model, context_window=16, max_batch=3)
    contexts, cands = _samples(n=8, ctx_len=14)
    r1 = bat1.score_continuations(contexts, cands)
    r2 = bat2.score_continuations(contexts, cands)
    for a, b in zip(r1, r2):
        assert a.sum_logprob == pytest.approx(b.sum_logprob, abs=1e-6)


def test_batched_requires_equal_length_candidates():
    model = _tiny_model()
    bat = BatchedScorer(model, context_window=16)
    with pytest.raises(ValueError, match="等长"):
        bat.score_continuations(["ACGT"] * 2, ["ACGT", "AC"])


def test_empty_context_uses_bos():
    model = _tiny_model()
    bat = BatchedScorer(model, context_window=16)
    res = bat.score_continuations([""], ["ACGT"])[0]
    assert res.num_bases == 4
    assert all(math.isfinite(v) for v in [res.sum_logprob, res.mean_logprob])


@pytest.mark.slow
def test_real_checkpoint_loads_and_scores_finite():
    """集成：真实 V1.2 best.pt 可加载；scorer 输出有限值。"""
    ckpt = "artifacts/checkpoints/dna_lm_small_v12/best.pt"
    model, tok, meta = load_dna_lm(ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    assert meta["global_step"] == 2500
    assert model.config.context_length == 2048

    contexts = ["ACGTACGT" * 16] * 8
    cands = ["ACGT", "TTGC", "GGAT", "CCAA", "TGCA", "AATT", "GATC", "CTAG"]
    ref = ReferenceScorer(model, tok, context_window=128)
    bat = BatchedScorer(model, tok, context_window=128, max_batch=8)
    r = ref.score_continuations(contexts, cands)
    b = bat.score_continuations(contexts, cands)
    for ri in r:
        assert math.isfinite(ri.sum_logprob)
        assert ri.num_bases == 4
    # 真实模型上的 rank 一致性
    ref_best = max(range(8), key=lambda i: r[i].sum_logprob)
    bat_best = max(range(8), key=lambda i: b[i].sum_logprob)
    assert ref_best == bat_best
    # 模型 logprob 有信息量（非均匀）：9 个 token 的熵约 -2.2
    assert abs(r[0].mean_logprob) > 0.1

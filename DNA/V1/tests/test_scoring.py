"""dna_lm.scoring 的单元测试（candidate-only logP、截断、滑动、batch）。"""

from __future__ import annotations

import math
import os
import random

import pytest
import torch

from dna_lm import (
    CausalDNAModel,
    DNAConfig,
    SingleBaseTokenizer,
    score_candidates,
    score_continuation,
)

# 本机将 torch 默认设为 128 个 CPU 线程，这在测试所用的微型模型上会造成
# 剧烈抖动（比 8 线程慢约 60 倍）。因此限制线程数。
torch.set_num_threads(min(8, (os.cpu_count() or 1)))

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda:0")


def tiny_model(context_length=32, device="cpu", seed=0, dropout=0.0):
    torch.manual_seed(seed)
    cfg = DNAConfig(
        vocab_size=9,
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=128,
        context_length=context_length,
        dropout=dropout,
    )
    return CausalDNAModel(cfg).to(device).eval()


def random_dna(n, rng=None):
    rng = rng or random.Random(0)
    return "".join(rng.choice("ACGT") for _ in range(n))


# ---------------------------------------------------------------------------
# 分词器
# ---------------------------------------------------------------------------


def test_tokenizer_roundtrip():
    tok = SingleBaseTokenizer()
    for s in ("", "ACGT", "ACGTNNN", "A" * 100 + "C" * 100):
        assert tok.decode(tok.encode(s)) == s
    assert tok.encode("A C G T") == [4, 3, 5, 3, 6, 3, 7]  # 空格 -> UNK
    assert tok.encode("RY") == [8, 8]  # 有歧义的 IUPAC -> N
    assert tok.encode("aCgT") == [4, 5, 6, 7]  # 转为大写
    with pytest.raises(ValueError):
        SingleBaseTokenizer(strict=True).encode("ACGT1")
    assert len(tok.encode("ACGTN")) == 5


def test_tokenizer_serialization(tmp_path):
    tok = SingleBaseTokenizer(strict=True)
    tok.save(tmp_path / "tok.json")
    tok2 = SingleBaseTokenizer.load(tmp_path / "tok.json")
    assert tok2.strict is True
    assert tok2.encode("ACGT") == [4, 5, 6, 7]
    with pytest.raises(ValueError):
        tok2.encode("X")


# ---------------------------------------------------------------------------
# candidate-only 打分
# ---------------------------------------------------------------------------


def _manual_score(model, context, candidate, tokenizer):
    """参考实现：每个候选 token 做一次前向传播。"""
    ctx = tokenizer.encode(context)
    cand = tokenizer.encode(candidate)
    max_len = model.config.context_length
    if len(ctx) > max_len:
        ctx = ctx[-max_len:]
    history = list(ctx) if ctx else [tokenizer.bos_token_id]
    logprobs = []
    dev = next(model.parameters()).device
    with torch.no_grad():
        for t in cand:
            prefix = history[-max_len:]
            inp = torch.tensor([prefix], dtype=torch.long, device=dev)
            lp = torch.log_softmax(model(inp).logits[0, -1], dim=-1)
            logprobs.append(float(lp[t].item()))
            history.append(t)
    return logprobs


@pytest.mark.parametrize("device", DEVICES)
def test_score_continuation_matches_manual(device):
    model = tiny_model(device=device)
    tok = SingleBaseTokenizer()
    context = random_dna(50)
    candidate = random_dna(20)
    res = score_continuation(
        context, candidate, model, tokenizer=tok, per_base=True, device=device
    )
    ref = _manual_score(model, context, candidate, tok)
    assert res.num_bases == len(candidate)
    assert res.per_base_logprob is not None
    assert len(res.per_base_logprob) == len(ref)
    for a, b in zip(res.per_base_logprob, ref):
        assert abs(a - b) < 1e-6
    assert abs(res.sum_logprob - math.fsum(ref)) < 1e-6
    assert abs(res.mean_logprob - math.fsum(ref) / len(ref)) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_score_only_counts_candidate(device):
    model = tiny_model(device=device)
    tok = SingleBaseTokenizer()
    # 相同候选、不同上下文 -> 分数不同（上下文有影响）
    r1 = score_continuation("AAAA", "ACGT", model, tokenizer=tok, device=device)
    r2 = score_continuation("CCCC", "ACGT", model, tokenizer=tok, device=device)
    assert r1.num_bases == 4 == r2.num_bases
    assert r1.sum_logprob != r2.sum_logprob
    # 改变候选中的一个碱基会改变分数
    r3 = score_continuation("AAAA", "ACGA", model, tokenizer=tok, device=device)
    assert r3.sum_logprob != r1.sum_logprob


@pytest.mark.parametrize("device", DEVICES)
def test_empty_candidate_and_context(device):
    model = tiny_model(device=device)
    tok = SingleBaseTokenizer()
    res = score_continuation("ACGT", "", model, tokenizer=tok, device=device)
    assert res.num_bases == 0
    assert res.sum_logprob == 0.0
    assert res.mean_logprob == 0.0
    res2 = score_continuation("", "AC", model, tokenizer=tok, device=device)
    assert res2.num_bases == 2 and math.isfinite(res2.sum_logprob)


# ---------------------------------------------------------------------------
# 上下文截断 / 长候选
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_context_left_truncation(device):
    cl = 16
    model = tiny_model(context_length=cl, device=device)
    tok = SingleBaseTokenizer()
    context = random_dna(200)
    candidate = random_dna(10)
    full = score_continuation(context, candidate, model, tokenizer=tok, device=device)
    truncated = score_continuation(
        context[-cl:], candidate, model, tokenizer=tok, device=device
    )
    assert full.num_bases == truncated.num_bases == len(candidate)
    assert abs(full.sum_logprob - truncated.sum_logprob) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_long_candidate_sliding_no_drop(device):
    cl = 16
    model = tiny_model(context_length=cl, device=device)
    tok = SingleBaseTokenizer()
    context = random_dna(50)
    candidate = random_dna(2 * cl + 17)  # 远超一个 window
    res = score_continuation(
        context, candidate, model, tokenizer=tok, per_base=True, device=device
    )
    assert res.num_bases == len(candidate)  # 没有任何丢弃
    ref = _manual_score(model, context, candidate, tok)
    assert len(res.per_base_logprob) == len(ref)
    for a, b in zip(res.per_base_logprob, ref):
        assert abs(a - b) < 1e-6
    assert abs(res.sum_logprob - math.fsum(ref)) < 1e-6


# ---------------------------------------------------------------------------
# N / 非法字符
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_n_and_illegal_characters(device):
    model = tiny_model(device=device)
    # N 是普通词表 token，按常规打分
    res_n = score_continuation("ACGT", "N", model, device=device)
    assert math.isfinite(res_n.sum_logprob)
    assert res_n.num_bases == 1
    # 非法字符 -> 默认转为 [UNK]，不抛异常
    res_bad = score_continuation("ACGT", "1-", model, device=device)
    assert math.isfinite(res_bad.sum_logprob)
    assert res_bad.num_bases == 2
    # strict 模式会拒绝
    with pytest.raises(ValueError):
        score_continuation("ACGT", "1-", model, device=device, strict=True)
    # 显式传入的 tokenizer 也会被使用
    tok = SingleBaseTokenizer()
    r = score_continuation("ACGT", "N", model, tokenizer=tok, device=device)
    assert r.num_bases == 1


# ---------------------------------------------------------------------------
# batch == 逐项一致性
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_batch_matches_per_item(device):
    cl = 24
    model = tiny_model(context_length=cl, device=device)
    tok = SingleBaseTokenizer()
    context = random_dna(100)  # 长于上下文 -> 触发截断
    candidates = [
        "",
        "A",
        random_dna(5),
        random_dna(cl),      # 恰好一个 window
        random_dna(cl + 1),  # 一次滑动步
        random_dna(3 * cl + 7),
    ]
    batch = score_candidates(
        context, candidates, model, tokenizer=tok, per_base=True, device=device
    )
    assert len(batch) == len(candidates)
    for cand, res in zip(candidates, batch):
        single = score_continuation(
            context, cand, model, tokenizer=tok, per_base=True, device=device
        )
        assert res.num_bases == single.num_bases == len(tok.encode(cand))
        # 批量与单行的 GEMM 形状可能略有不同；它们必须在正常浮点
        # 容差范围内保持等价。
        assert abs(res.sum_logprob - single.sum_logprob) < 1e-4
        assert abs(res.mean_logprob - single.mean_logprob) < 1e-4
        assert len(res.per_base_logprob) == len(single.per_base_logprob)
        for a, b in zip(res.per_base_logprob, single.per_base_logprob):
            assert abs(a - b) < 1e-4


# ---------------------------------------------------------------------------
# 无目标泄漏 / BOS 前缀
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_no_target_leakage(device):
    """被打分的 token 只是目标：它绝不会进入用于生成其自身 logits 的
    模型输入。"""
    model = tiny_model(device=device)
    tok = SingleBaseTokenizer()
    context = random_dna(20)
    candidate = "ACGT"
    cand_ids = tok.encode(candidate)
    ctx_ids = tok.encode(context)
    max_len = model.config.context_length
    res = score_continuation(
        context, candidate, model, tokenizer=tok, per_base=True, device=device
    )
    history = list(ctx_ids)
    dev = next(model.parameters()).device
    with torch.no_grad():
        for t, cid in enumerate(cand_ids):
            prefix = history[-max_len:]
            # (a) score[t] 必须等于最后一个 prefix 位置的 log P(cid | prefix)，
            # 其中 prefix 不包含 cid
            lp = torch.log_softmax(
                model(torch.tensor([prefix], dtype=torch.long, device=dev)).logits[0, -1],
                dim=-1,
            )
            assert res.per_base_logprob[t] == float(lp[cid].item())
            # (a2) 显式防泄漏：旧的（错误）做法把目标追加到输入并对其
            # 自身的 logits[-1] 打分，必须得到不同的值 —— token 自身的
            # embedding 绝不能对自身的概率有贡献
            lp_leaky = torch.log_softmax(
                model(torch.tensor([prefix + [cid]], dtype=torch.long, device=dev)
                      ).logits[0, -1],
                dim=-1,
            )
            assert res.per_base_logprob[t] != float(lp_leaky[cid].item())
            # (b) 因果性证明：追加目标 token 不得改变用于它的任何 logits
            # （位置 < len(prefix)）。两次前向的形状不同，这可能使 fp32
            # kernel 的归约结果偏移约 1e-7（若有泄漏则会表现为 O(1) 的差异）。
            with_tgt = model(
                torch.tensor([prefix + [cid]], dtype=torch.long, device=dev)
            ).logits[0, :-1]
            without = model(
                torch.tensor([prefix], dtype=torch.long, device=dev)
            ).logits[0]
            torch.testing.assert_close(with_tgt, without, rtol=1e-5, atol=1e-6)
            history.append(cid)
    # (c) 只改变最后一个候选碱基，既不会改变此前的逐碱基分数，也不会
    # 改变读取这些分数所依据的 logits
    res_a = score_continuation(
        context, "ACGT", model, tokenizer=tok, per_base=True, device=device
    )
    res_b = score_continuation(
        context, "ACGA", model, tokenizer=tok, per_base=True, device=device
    )
    assert res_a.per_base_logprob[:3] == res_b.per_base_logprob[:3]
    assert res_a.per_base_logprob[3] != res_b.per_base_logprob[3]


@pytest.mark.parametrize("device", DEVICES)
def test_empty_context_uses_bos_prefix(device):
    """空上下文 -> 第一个候选 token 针对 [BOS] 打分。"""
    model = tiny_model(device=device)
    tok = SingleBaseTokenizer()
    dev = next(model.parameters()).device
    with torch.no_grad():
        # 空上下文：P(first | [BOS])
        res = score_continuation(
            "", "A", model, tokenizer=tok, per_base=True, device=device
        )
        lp_bos = torch.log_softmax(
            model(torch.tensor([[tok.bos_token_id]], dtype=torch.long, device=dev)
                  ).logits[0, 0], dim=-1)
        assert res.num_bases == 1
        assert res.per_base_logprob[0] == float(lp_bos[tok.encode("A")[0]].item())
        # 非空上下文：P(first | 最后一个上下文 token)
        res2 = score_continuation(
            "CG", "A", model, tokenizer=tok, per_base=True, device=device
        )
        lp_ctx = torch.log_softmax(
            model(torch.tensor([tok.encode("CG")], dtype=torch.long, device=dev)
                  ).logits[0, 1], dim=-1)
        assert res2.per_base_logprob[0] == float(lp_ctx[tok.encode("A")[0]].item())
    # 两种首个 token 的定义确实不同
    assert res.sum_logprob != res2.sum_logprob
    # 且空上下文打分对多 token 候选也有良好定义
    res3 = score_continuation("", "AC", model, tokenizer=tok, device=device)
    assert res3.num_bases == 2 and math.isfinite(res3.sum_logprob)


@pytest.mark.parametrize("device", DEVICES)
def test_batch_empty_input(device):
    model = tiny_model(device=device)
    assert score_candidates("ACGT", [], model, device=device) == []
    res = score_candidates("ACGT", ["AC", "G"], model, device=device)
    assert len(res) == 2
    assert res[0].num_bases == 2 and res[1].num_bases == 1


# ---------------------------------------------------------------------------
# 杂项
# ---------------------------------------------------------------------------


def test_score_result_as_dict():
    from dna_lm import ScoreResult

    r = ScoreResult(sum_logprob=-3.5, mean_logprob=-1.75, num_bases=2,
                    per_base_logprob=(-1.0, -2.5))
    d = r.as_dict()
    assert d["num_bases"] == 2 and d["per_base_logprob"] == [-1.0, -2.5]
    assert isinstance(d["sum_logprob"], float)


@pytest.mark.parametrize("device", DEVICES)
def test_scoring_deterministic_in_eval(device):
    """即使启用了 dropout 的模型也必须确定性打分（eval 模式）。"""
    torch.manual_seed(1)
    model = tiny_model(device=device, dropout=0.1)
    model.train()  # 调用方将其留在 train 模式
    context, candidate = random_dna(30), random_dna(10)
    a = score_continuation(context, candidate, model, device=device)
    b = score_continuation(context, candidate, model, device=device)
    assert a.sum_logprob == b.sum_logprob
    assert model.training is True  # 调用方状态已恢复

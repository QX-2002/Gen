"""dna_lm.training 的单元测试（仅引擎、CPU；不需要真实 FASTA 数据）。

覆盖所需的训练细节：

1. 一次 optimizer step 是有限的，且会改变模型参数；
2. Trainer checkpoint 往返可恢复模型权重、global step、optimizer 状态
   和 scheduler 状态，并且训练可以继续；
3. 固定 seed 的评估可复现（确定性 loader + metrics）；
4. loss 和评估 metrics（n_tokens、逐碱基计数、accuracy）中忽略 PAD
   位置，且 PAD 与 -100 masking 结果一致。

所有测试都在 CPU 上用微型模型运行，因此速度快，也不会与其它地方的
GPU 工作争抢资源。
"""

from __future__ import annotations

import math
import os
import random

import pytest
import torch
import torch.nn.functional as F
import yaml

from dna_lm import CausalDNAModel, DNAConfig, DNATokenizer
from dna_lm.training import (
    TrainingConfig,
    Trainer,
    compute_loss,
    evaluate,
    load_yaml_config,
    prepare_batch,
    resolve_precision,
)

# 本机将 torch 默认设为 128 个 CPU 线程，这在测试所用的微型模型上会造成
# 剧烈抖动。因此限制线程数（与其它测试文件相同）。
torch.set_num_threads(min(8, (os.cpu_count() or 1)))

DEVICE = torch.device("cpu")
C = 32                 # context_length
VOCAB = 9              # [PAD,BOS,EOS,UNK,A,C,G,T,N]
PAD = 0
BASES = [4, 5, 6, 7, 8]  # A C G T N
N_BASE = 8


# ---------------------------------------------------------------------------
# fixtures / 辅助函数
# ---------------------------------------------------------------------------


def tiny_config(**overrides) -> DNAConfig:
    base = dict(
        vocab_size=VOCAB,
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=128,
        context_length=C,
        dropout=0.0,
        tie_input_output_embeddings=True,
    )
    base.update(overrides)
    return DNAConfig(**base)


def make_trainer_cfg(tmp_path, **overrides) -> TrainingConfig:
    base = dict(
        seed=0,
        learning_rate=1e-3,
        weight_decay=0.0,
        warmup_steps=2,
        micro_batch_size=4,
        gradient_accumulation_steps=2,
        max_steps=4,
        eval_interval=0,
        eval_batches=4,
        save_interval=0,
        log_interval=1,
        num_workers=0,
        device="cpu",
        precision="fp32",
        checkpoint_dir=str(tmp_path / "ckpt"),
        log_dir=str(tmp_path / "log"),
        run_name="t",
        model={"context_length": C, "vocab_size": VOCAB},
    )
    base.update(overrides)
    return TrainingConfig.from_dict(base)


def make_window(rng, pad_n: int = 0):
    seq = [rng.choice(BASES) for _ in range(C + 1)]
    input_ids = list(seq[:C])
    labels = list(seq[1: C + 1])
    if pad_n:
        input_ids[-pad_n:] = [PAD] * pad_n
        labels[-pad_n:] = [PAD] * pad_n
    return input_ids, labels


class TinyDataset(torch.utils.data.Dataset):
    """确定性（基于 seed）的 window；每第 ``pad_every`` 个 item 在 input
    和 target 中都有 ``pad_n`` 个末尾 PAD 位置。"""

    def __init__(self, seed=0, n=32, pad_every=4, pad_n=3):
        rng = random.Random(seed)
        self.items = []
        for i in range(n):
            pad = pad_n if (i % pad_every == 0) else 0
            self.items.append(make_window(rng, pad))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        a, b = self.items[idx]
        return torch.tensor(a, dtype=torch.long), torch.tensor(b, dtype=torch.long)


def make_loader(seed=0, n=32, batch=4, pad_every=4, pad_n=3):
    return torch.utils.data.DataLoader(
        TinyDataset(seed=seed, n=n, pad_every=pad_every, pad_n=pad_n),
        batch_size=batch,
        shuffle=False,
    )


# ---------------------------------------------------------------------------
# 1. optimizer step：有限且会改变参数
# ---------------------------------------------------------------------------


def test_optimizer_step_finite_and_params_change(tmp_path):
    torch.manual_seed(0)
    tok = DNATokenizer()
    cfg = make_trainer_cfg(tmp_path)
    trainer = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg,
    )
    before = {n: p.detach().clone() for n, p in trainer.model.named_parameters()}

    loss, ntok = trainer.forward_backward(next(iter(trainer.train_loader)), 0)
    assert math.isfinite(loss), f"loss not finite: {loss}"
    assert ntok > 0

    trainer.optimizer_step()
    assert trainer.global_step == 1
    assert trainer.last_grad_norm is not None
    assert math.isfinite(trainer.last_grad_norm), f"grad norm not finite: {trainer.last_grad_norm}"
    assert trainer.optimizer.param_groups[0]["lr"] > 0

    n_changed = sum(
        1 for n, p in trainer.model.named_parameters()
        if not torch.equal(before[n], p)
    )
    assert n_changed > 0, "optimizer step did not change any parameter"


# ---------------------------------------------------------------------------
# 2. checkpoint 往返：model / global_step / optimizer / scheduler
# ---------------------------------------------------------------------------


def test_checkpoint_restores_model_step_optimizer_scheduler(tmp_path):
    torch.manual_seed(1)
    tok = DNATokenizer()
    cfg = make_trainer_cfg(tmp_path, max_steps=4)
    tr = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg,
    )
    tr.train()
    assert tr.global_step == 4

    ckpt = torch.load(tr.cp_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt["format"] == "dna_lm_checkpoint"
    assert ckpt["global_step"] == 4
    assert set(ckpt.keys()) >= {
        "model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
        "tokenizer", "config", "rng_state", "global_step",
    }

    # 恢复到全新的 trainer（相同模型结构、相同 config seed）
    tr2 = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg,
    )
    tr2.load_checkpoint()

    # 模型权重
    s1, s2 = tr.model.state_dict(), tr2.model.state_dict()
    assert set(s1) == set(s2)
    for k in s1:
        assert torch.equal(s1[k], s2[k]), f"model state mismatch at {k}"

    # global step / 已见 token 数
    assert tr2.global_step == tr.global_step == 4
    assert tr2.tokens_seen == tr.tokens_seen > 0

    # optimizer 状态（param group + 逐参数状态张量）
    o1, o2 = tr.optimizer.state_dict(), tr2.optimizer.state_dict()
    assert o1["param_groups"] == o2["param_groups"]
    assert set(o1["state"]) == set(o2["state"])
    for k in o1["state"]:
        assert set(o1["state"][k]) == set(o2["state"][k])
        for sub in o1["state"][k]:
            v1, v2 = o1["state"][k][sub], o2["state"][k][sub]
            if isinstance(v1, torch.Tensor):
                assert torch.equal(v1, v2), f"optimizer state {k}.{sub} differs"
            else:
                assert v1 == v2, f"optimizer state {k}.{sub} differs"

    # scheduler 状态
    assert tr2.scheduler.last_epoch == tr.scheduler.last_epoch
    assert tr2.optimizer.param_groups[0]["lr"] == pytest.approx(
        tr.optimizer.param_groups[0]["lr"], rel=1e-12
    )

    # 且训练可以从恢复的状态继续
    cfg3 = make_trainer_cfg(tmp_path, max_steps=6)
    tr3 = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg3,
    )
    tr3.load_checkpoint()
    tr3.train()
    assert tr3.global_step == 6


# ---------------------------------------------------------------------------
# 3. 固定 seed 的评估可复现
# ---------------------------------------------------------------------------


def test_fixed_seed_eval_reproducible(tmp_path):
    torch.manual_seed(2)
    tok = DNATokenizer()
    model = CausalDNAModel(tiny_config())
    loader = make_loader(seed=5, n=16, batch=4)

    m1 = evaluate(model, loader, tok, device=DEVICE, precision="fp32", split="test")
    m2 = evaluate(model, loader, tok, device=DEVICE, precision="fp32", split="test")
    deterministic_keys = [
        "mean_ce", "perplexity", "accuracy", "n_tokens",
        "base_accuracy", "base_loss", "base_counts",
    ]
    for k in deterministic_keys:
        assert m1[k] == m2[k], f"metric '{k}' not reproducible: {m1[k]} vs {m2[k]}"

    # 相同 seed 的全新 loader 产生相同 window -> 相同 metrics
    loader_b = make_loader(seed=5, n=16, batch=4)
    m3 = evaluate(model, loader_b, tok, device=DEVICE, precision="fp32", split="test")
    assert m3["mean_ce"] == m1["mean_ce"]
    assert m3["n_tokens"] == m1["n_tokens"]


# ---------------------------------------------------------------------------
# 4. loss 与评估 metrics 中忽略 PAD
# ---------------------------------------------------------------------------


def test_pad_ignored_in_loss_and_metrics(tmp_path):
    torch.manual_seed(3)
    tok = DNATokenizer()
    model = CausalDNAModel(tiny_config())
    model.eval()

    rng = random.Random(7)
    seq = [rng.choice(BASES) for _ in range(C + 1)]
    input_ids = torch.tensor([seq[:C]], dtype=torch.long)
    labels = torch.tensor([seq[1: C + 1]], dtype=torch.long)
    pad_positions = [5, 6, 7]

    labels_pad = labels.clone()
    labels_pad[0, pad_positions] = PAD
    labels_neg = labels.clone()
    labels_neg[0, pad_positions] = -100

    with torch.no_grad():
        logits = model(input_ids).logits

    # PAD masking 与 -100 masking 的 loss 必须一致
    loss_pad = compute_loss(logits, labels_pad, ignore_index=PAD)
    loss_neg = compute_loss(logits, labels_neg, ignore_index=-100)
    assert loss_pad.item() == pytest.approx(loss_neg.item(), rel=1e-6)

    # ...且等于仅对非 PAD 位置手工计算的 CE
    per_token = F.cross_entropy(
        logits[0].reshape(-1, VOCAB), labels[0].reshape(-1), reduction="none"
    )
    valid = torch.ones(C, dtype=torch.bool)
    valid[pad_positions] = False
    manual = per_token[valid].mean()
    assert loss_pad.item() == pytest.approx(manual.item(), rel=1e-5)

    # prepare_batch：n_tokens 只统计合法（非 PAD）目标
    pb = prepare_batch(
        {"input_ids": input_ids, "labels": labels_pad}, DEVICE, PAD
    )
    assert pb["ignore_index"] == PAD
    assert pb["n_tokens"] == C - len(pad_positions)
    pb2 = prepare_batch(
        {"input_ids": input_ids, "labels": labels_neg}, DEVICE, PAD
    )
    assert pb2["ignore_index"] == -100
    assert pb2["n_tokens"] == C - len(pad_positions)

    # evaluate()：n_tokens、逐碱基计数和 accuracy 忽略 PAD
    ds = torch.utils.data.TensorDataset(input_ids, labels_pad)
    loader = torch.utils.data.DataLoader(ds, batch_size=1)
    met = evaluate(model, loader, tok, device=DEVICE, precision="fp32", split="test")
    assert met["n_tokens"] == C - len(pad_positions)
    assert sum(met["base_counts"].values()) == met["n_tokens"]
    assert met["base_counts"]["N"] == int((labels[0][valid] == N_BASE).sum())

    preds = logits[0].argmax(dim=-1)
    expected_acc = (preds[valid] == labels[0][valid]).float().mean().item()
    assert met["accuracy"] == pytest.approx(expected_acc, rel=1e-5)
    assert met["mean_ce"] == pytest.approx(loss_pad.item(), rel=1e-5)
    assert met["perplexity"] == pytest.approx(math.exp(loss_pad.item()), rel=1e-5)


# ---------------------------------------------------------------------------
# 5. config 接线（低成本健全性检查）
# ---------------------------------------------------------------------------


def test_config_yaml_load_and_precision_alias(tmp_path):
    p = tmp_path / "cfg.yaml"
    with open(p, "w", encoding="utf-8") as f:
        yaml.dump(
            {
                "micro_batch_size": 8,
                "gradient_accumulation_steps": 8,
                "max_steps": 100,
                "precision": "bf16_if_supported_else_fp16_else_fp32",
                "model": {"context_length": 512, "vocab_size": 9},
                "data": {"max_train_bases": 10_000_000, "val_contigs": ["chr21"]},
            },
            f,
        )
    cfg = TrainingConfig.from_dict(load_yaml_config(p))
    assert cfg.micro_batch_size == 8
    assert cfg.effective_batch_size == 64
    assert cfg.model["context_length"] == 512
    assert cfg.data["max_train_bases"] == 10_000_000

    # 规格中的长 precision 别名像 "auto" 一样解析（CPU -> fp32）
    assert resolve_precision("bf16_if_supported_else_fp16_else_fp32", DEVICE) == "fp32"
    assert resolve_precision("auto", DEVICE) == "fp32"


# ---------------------------------------------------------------------------
# 6. best.pt：validation CE 改善时原子保存；绝不会被轮转删除
# ---------------------------------------------------------------------------


def test_best_checkpoint_saved_on_val_improvement(tmp_path, monkeypatch):
    """受控的 validation CE -> best.pt 恰在改善时写入，带有可续训标记，
    并且在 checkpoint 轮转后仍然保留。"""
    # 确定性假评估：每次 eval 调用产生一个 CE（eval_interval=2）
    ces = iter([3.0, 2.5, 2.5, 2.0])  # 在 step 2、4、6、8 评估

    def fake_evaluate(*args, **kwargs):
        return {"mean_ce": next(ces)}

    monkeypatch.setattr("dna_lm.training.evaluate", fake_evaluate)

    torch.manual_seed(11)
    tok = DNATokenizer()
    # 激进轮转（keep_last=1）证明 best.pt / latest.pt 会被保留
    cfg = make_trainer_cfg(
        tmp_path,
        max_steps=8,
        eval_interval=2,
        save_interval=0,
        keep_last_checkpoints=1,
        milestone_interval=0,
    )
    tr = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg,
    )
    tr.train()

    best_path = tr.cp_dir / "best.pt"
    assert best_path.exists(), "best.pt should exist after CE improvement"
    assert (tr.cp_dir / "latest.pt").exists()
    assert tr.best_val_ce == 2.0
    assert tr.best_step == 8  # 最后一次有改善的 eval（step 8）

    # checkpoint 目录中不残留原子保存的临时文件
    assert list(tr.cp_dir.glob(".*.tmp.*")) == [], "atomic save left temp files"

    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    assert ckpt["format"] == "dna_lm_checkpoint"  # 完全可续训的 schema
    assert ckpt["best"] is True
    assert ckpt["val_ce"] == 2.0
    assert ckpt["best_step"] == 8
    assert ckpt["global_step"] == 8
    assert ckpt["best_val_ce"] == 2.0
    assert set(ckpt.keys()) >= {
        "model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
        "tokenizer", "config", "rng_state", "global_step",
    }

    # 轮转（最后一次保存时 keep_last=1）不得删除 best.pt
    step_files = sorted(tr.cp_dir.glob("step-*.pt"))
    assert {int(p.stem.rsplit("-", 1)[-1]) for p in step_files} == {8}
    assert best_path.exists()

    # best.pt 可直接用于续训
    tr2 = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg,
    )
    tr2.load_checkpoint(best_path)
    assert tr2.global_step == 8
    assert tr2.best_val_ce == 2.0
    assert tr2.best_step == 8


def test_best_checkpoint_unchanged_without_improvement(tmp_path, monkeypatch):
    """best.pt 保留最优权重：未改善的 eval 不会覆盖它，也不会推进
    best_step。"""
    ces = iter([3.0, 2.5, 2.7, 2.6])  # 在 step 2 和 4 改善；6/8 未改善

    def fake_evaluate(*args, **kwargs):
        return {"mean_ce": next(ces)}

    monkeypatch.setattr("dna_lm.training.evaluate", fake_evaluate)

    torch.manual_seed(12)
    tok = DNATokenizer()
    cfg = make_trainer_cfg(
        tmp_path,
        max_steps=8,
        eval_interval=2,
        save_interval=0,
        keep_last_checkpoints=5,
        milestone_interval=0,
    )
    tr = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg,
    )
    tr.train()

    assert tr.best_val_ce == 2.5
    assert tr.best_step == 4
    ckpt = torch.load(tr.cp_dir / "best.pt", map_location="cpu", weights_only=False)
    assert ckpt["val_ce"] == 2.5
    assert ckpt["best_step"] == 4
    assert ckpt["global_step"] == 4  # 权重冻结在改善的那一步


# ---------------------------------------------------------------------------
# 7. checkpoint 轮转：保留最近 N 个 + milestones；latest/best 绝不删除
# ---------------------------------------------------------------------------


def _step_numbers(cp_dir) -> set:
    return {
        int(p.stem.rsplit("-", 1)[-1])
        for p in sorted(cp_dir.glob("step-*.pt"))
    }


def test_checkpoint_rotation_keeps_recent_and_milestones(tmp_path):
    """在 12 个 step 上 save_interval=1，keep_last=3 / milestone=5 会保留
    {milestones} ∪ {最近 3 个}，以及可续训的 latest.pt。"""
    torch.manual_seed(13)
    tok = DNATokenizer()
    cfg = make_trainer_cfg(
        tmp_path,
        max_steps=12,
        eval_interval=0,
        save_interval=1,
        keep_last_checkpoints=3,
        milestone_interval=5,
        log_interval=100,
    )
    tr = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg,
    )
    tr.train()
    assert tr.global_step == 12

    # milestones {5, 10} ∪ recent-3 {10, 11, 12}
    assert _step_numbers(tr.cp_dir) == {5, 10, 11, 12}
    assert (tr.cp_dir / "latest.pt").exists()

    # 每个保留的 step checkpoint 都是有效且可加载的 checkpoint
    for p in sorted(tr.cp_dir.glob("step-*.pt")):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        assert ck["format"] == "dna_lm_checkpoint"

    # 轮转后续训仍然可行并继续轮转
    tr2 = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg,
    )
    tr2.load_checkpoint()  # 自动发现 latest.pt
    assert tr2.global_step == 12

    cfg3 = make_trainer_cfg(
        tmp_path,
        max_steps=14,
        eval_interval=0,
        save_interval=1,
        keep_last_checkpoints=3,
        milestone_interval=5,
        log_interval=100,
    )
    tr3 = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg3,
    )
    tr3.load_checkpoint()
    tr3.train()
    assert tr3.global_step == 14
    # step 11 被轮转删除；milestone 5/10 和最近 {12,13,14} 保留
    assert _step_numbers(tr3.cp_dir) == {5, 10, 12, 13, 14}
    assert (tr3.cp_dir / "latest.pt").exists()


def test_checkpoint_rotation_recent_only_and_disabled(tmp_path):
    """milestone_interval=0 只保留最近 N 个；keep_last=0 保留全部
    （历史行为）。"""
    torch.manual_seed(14)
    tok = DNATokenizer()

    cfg = make_trainer_cfg(
        tmp_path,
        max_steps=8,
        eval_interval=0,
        save_interval=1,
        keep_last_checkpoints=3,
        milestone_interval=0,
        log_interval=100,
        run_name="recent_only",
    )
    tr = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg,
    )
    tr.train()
    assert _step_numbers(tr.cp_dir) == {6, 7, 8}

    cfg2 = make_trainer_cfg(
        tmp_path,
        max_steps=6,
        eval_interval=0,
        save_interval=1,
        keep_last_checkpoints=0,   # 禁用轮转
        milestone_interval=10000,
        log_interval=100,
        run_name="no_rotation",
    )
    tr2 = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg2,
    )
    tr2.train()
    assert _step_numbers(tr2.cp_dir) == {1, 2, 3, 4, 5, 6}


def test_checkpoint_rotation_never_deletes_best(tmp_path, monkeypatch):
    """即使所有 step checkpoint 都被裁剪，best.pt 仍会在轮转后保留。"""
    ces = iter([4.0, 3.0, 3.5])

    def fake_evaluate(*args, **kwargs):
        return {"mean_ce": next(ces)}

    monkeypatch.setattr("dna_lm.training.evaluate", fake_evaluate)

    torch.manual_seed(15)
    tok = DNATokenizer()
    cfg = make_trainer_cfg(
        tmp_path,
        max_steps=6,
        eval_interval=2,       # 在 step 2、4、6 评估 -> 在 2、4 有改善
        save_interval=1,
        keep_last_checkpoints=1,
        milestone_interval=0,
        log_interval=100,
    )
    tr = Trainer(
        CausalDNAModel(tiny_config()), tok,
        make_loader(seed=1), make_loader(seed=2), config=cfg,
    )
    tr.train()
    # 轮转后只保留最新的 step checkpoint；best.pt 与 latest.pt 保留
    assert _step_numbers(tr.cp_dir) == {6}
    assert (tr.cp_dir / "best.pt").exists()
    assert (tr.cp_dir / "latest.pt").exists()
    ck = torch.load(tr.cp_dir / "best.pt", map_location="cpu", weights_only=False)
    assert ck["val_ce"] == 3.0 and ck["best_step"] == 4

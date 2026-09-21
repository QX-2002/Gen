"""训练 batch stream（step-pure-function 方案）的断点续训一致性测试。

被测需求：在 ``Trainer.load_checkpoint`` 之后，*后续*的 window 索引 / batch
顺序必须与相同 seed 下未中断运行所产生的结果完全一致——适用于
``num_workers`` 取 {0, 2}，以及在中途和恰好在 epoch 边界保存 checkpoint 的
两种情况。

保证这一点的方案（实现在 ``dna_lm.training`` / ``dna_lm.dataset`` 中）：

* train DataLoader **不**做 shuffle：每个 epoch 的 window 列表在
  ``make_train_windows(seed, epoch)`` 内部生成*并*打乱，因此 batch stream
  是 ``(seed, epoch, position)`` 的纯函数，与 ``num_workers`` 无关；
* Trainer 在每个 epoch 开始时通过 ``DNAWindowDataset.set_epoch(epoch)``
  重建该 epoch 的 window 列表；
* checkpoint 记录 ``position_in_epoch``（当前 epoch 中已提供的 batch 数）；
  断点续训时 Trainer 先跳过续训 epoch 中对应数量的 batch，然后再处理
  （并且只有到那时才推进 epoch 计数器）。

一切都在 CPU 上运行，使用微型模型和微型合成 FASTA，走真实的
``build_training_loaders`` + ``Trainer`` 流程。

运行（Genesis2.5.1）：
    conda run -n Genesis2.5.1 python -m pytest tests/test_resume_stream.py -q
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import pytest
import torch

torch.set_num_threads(min(8, (os.cpu_count() or 1)))

from dna_lm import CausalDNAModel, DNAConfig, DNATokenizer  # noqa: E402
from dna_lm.training import TrainingConfig, Trainer, build_training_loaders  # noqa: E402

CTX = 16            # context_length（一个 window = CTX + 1 = 17 个碱基）
BS = 4              # micro_batch_size
GA = 2              # gradient_accumulation_steps
NW = 512            # 每个 epoch 的 train window 数（512 * 17 = 8704 个碱基）
BATCHES_PER_EPOCH = NW // BS          # 128
STEPS_PER_EPOCH = BATCHES_PER_EPOCH // GA  # 64（无残缺 window）
S = 100             # 未中断参考运行的总步数
S0_MID = 30         # 中途中断（epoch 1，position 60）
S0_BOUNDARY = 64    # epoch 边界中断（position == BATCHES_PER_EPOCH）


# ---------------------------------------------------------------------------
# fixtures / 辅助函数
# ---------------------------------------------------------------------------


def synthetic_fasta(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    seqs = {
        "chr1": "".join(random.Random(1).choice("ACGT") for _ in range(20_000)),
        "chr21": "".join(random.Random(2).choice("ACGT") for _ in range(5_000)),
        "chr22": "".join(random.Random(3).choice("ACGT") for _ in range(5_000)),
        "chrM": "".join(random.Random(4).choice("ACGT") for _ in range(1_000)),
    }
    body = []
    for name, seq in seqs.items():
        body.append(f">{name}")
        for i in range(0, len(seq), 60):
            body.append(seq[i : i + 60])
    p = root / "hs1.fa"
    p.write_text("\n".join(body) + "\n", encoding="ascii")
    return root


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    return synthetic_fasta(tmp_path_factory.mktemp("resume_data"))


def make_cfg(tmp: Path, data_root: Path, run_name: str, max_steps: int,
             num_workers: int) -> TrainingConfig:
    return TrainingConfig.from_dict(
        {
            "seed": 42,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "warmup_steps": 1,
            "micro_batch_size": BS,
            "gradient_accumulation_steps": GA,
            "max_steps": max_steps,
            "eval_interval": 0,
            "save_interval": 0,
            "log_interval": 1,
            "num_workers": num_workers,
            "device": "cpu",
            "precision": "fp32",
            "checkpoint_dir": str(tmp / "ckpt"),
            "log_dir": str(tmp / "log"),
            "run_name": run_name,
            "model": {"context_length": CTX, "vocab_size": 9},
            "data": {
                "data_dir": str(data_root),
                "context_length": CTX,
                "max_train_bases": NW * (CTX + 1),
                "max_val_bases": 1_000,
                "max_test_bases": 1_000,
                "val_contigs": ["chr21"],
                "test_contigs": ["chr22"],
                "exclude_contigs": ["chrM"],
                "include_sex_in_train": True,
                "seed": 42,
                "chunk_size": 1 << 20,
                "cache": False,  # 封闭测试：不写 artifacts/cache
            },
        }
    )


def tiny_model() -> CausalDNAModel:
    return CausalDNAModel(
        DNAConfig(
            vocab_size=9, num_layers=1, hidden_size=32, num_attention_heads=2,
            intermediate_size=64, context_length=CTX, dropout=0.0,
            tie_input_output_embeddings=True,
        )
    )


class RecordingLoader:
    """对 train DataLoader 的代理，在主进程中记录每个所提供 window 的
    标识 ``(contig, start)``，按 batch 分组。

    适用于任意 ``num_workers`` 以及两种断点续训机制：对于未 shuffle 的
    loader，第 ``k`` 个 batch 覆盖当前 epoch window 列表中的
    ``[sampler_start + k*B, sampler_start + (k+1)*B)``。代理了
    ``sampler`` / ``batch_size``，从而以与生产环境完全相同的方式走通
    Trainer 的 offset-sampler 续训路径（``_OffsetSequentialSampler.set_start``）。
    """

    def __init__(self, loader, batch_size: int):
        self._loader = loader
        self._bs = batch_size
        self.log: list = []  # 每个 batch 的 (contig, start) 元组列表

    @property
    def dataset(self):
        return self._loader.dataset

    @property
    def sampler(self):
        return self._loader.sampler

    @property
    def batch_size(self):
        return self._loader.batch_size

    def __len__(self):
        return len(self._loader)

    def __iter__(self):
        sampler = getattr(self._loader, "sampler", None)
        start = getattr(sampler, "start", 0) or 0  # window 索引偏移
        for k, batch in enumerate(self._loader):
            windows = getattr(self._loader.dataset, "windows", [])
            lo, hi = start + k * self._bs, start + (k + 1) * self._bs
            self.log.append([(n, s) for (_f, n, s) in windows[lo:hi]])
            yield batch


def run(tmp: Path, data_root: Path, max_steps: int, num_workers: int,
        run_name: str, resume_from=None):
    cfg = make_cfg(tmp, data_root, run_name, max_steps, num_workers)
    tok = DNATokenizer()
    train_loader, val_loader, _test, _plan = build_training_loaders(cfg, tok)
    rec = RecordingLoader(train_loader, BS)
    tr = Trainer(tiny_model(), tok, rec, val_loader, config=cfg)
    if resume_from is not None:
        tr.load_checkpoint(resume_from)
    tr.train()
    return rec, tr


def per_step(log, group: int = GA):
    """将每个 batch 的标识按 step 分组（每个 step 含 GA 个 batch）。"""
    assert len(log) % group == 0, f"log length {len(log)} not a multiple of {group}"
    return [tuple(sum(log[i * group : (i + 1) * group], [])) for i in range(len(log) // group)]


def interrupted_stream(tmp, data_root, s0, num_workers):
    """返回（未中断的每步 stream，续训后的每步 stream）。"""
    # A) 未中断的参考运行
    rec_a, tr_a = run(tmp, data_root, S, num_workers, "A")
    assert tr_a.global_step == S
    steps_a = per_step(rec_a.log)
    assert len(steps_a) == S

    # B) 中断运行 -> 恰好在 step s0 保存 checkpoint
    rec_b, tr_b = run(tmp, data_root, s0, num_workers, "B")
    assert tr_b.global_step == s0
    ckpt_path = tr_b.cp_dir / f"step-{s0:06d}.pt"
    assert ckpt_path.exists(), f"checkpoint at step {s0} missing"

    # C) 全新流程，从 B 的 checkpoint 续训
    rec_c, tr_c = run(tmp, data_root, S, num_workers, "C", resume_from=ckpt_path)
    assert tr_c.global_step == S
    # 断点续训机制因 loader 而异：使用生产环境的 offset sampler 时，
    # loader 自身从中断位置开始（不会 yield 被跳过的 batch）；使用普通
    # loader 时，trainer 在迭代中跳过 ``position % L`` 个 batch，记录器
    # 也会记录它们。裁剪掉这类已记录但未处理的前缀。
    extra = len(rec_c.log) - (S - s0) * GA
    assert extra in (0, (s0 * GA) % BATCHES_PER_EPOCH), (
        f"unexpected number of logged-but-unprocessed batches: {extra}"
    )
    if extra:
        rec_c.log = rec_c.log[extra:]
    steps_c = per_step(rec_c.log)
    assert len(steps_c) == S - s0
    return steps_a, steps_c, rec_a, rec_c


# ---------------------------------------------------------------------------
# 1. checkpoint 记录 epoch 内的 stream 位置
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "max_steps,expected_position",
    [(S0_MID, S0_MID * GA), (S0_BOUNDARY, BATCHES_PER_EPOCH)],
    ids=["mid-epoch", "epoch-boundary"],
)
def test_checkpoint_stores_position_in_epoch(tmp_path, data_root, max_steps, expected_position):
    run_name = f"pos_{max_steps}"
    cfg = make_cfg(tmp_path, data_root, run_name, max_steps, 0)
    cfg.save_interval = max_steps  # 强制在最后一步保存
    tok = DNATokenizer()
    train_loader, val_loader, _test, _plan = build_training_loaders(cfg, tok)
    rec = RecordingLoader(train_loader, BS)
    tr = Trainer(tiny_model(), tok, rec, val_loader, config=cfg)
    tr.train()

    assert tr.global_step == max_steps
    assert tr._position_in_epoch == expected_position, (
        f"expected {expected_position} batches consumed in epoch "
        f"{tr.epoch}, got {tr._position_in_epoch}"
    )

    ckpt = torch.load(tr.cp_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt["format"] == "dna_lm_checkpoint"
    assert ckpt["global_step"] == max_steps
    assert ckpt["epoch"] == 1  # 这里所有操作都发生在第一个 epoch 内
    assert ckpt["position_in_epoch"] == expected_position


# ---------------------------------------------------------------------------
# 2. 续训后的 batch stream == 未中断的 batch stream
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.parametrize(
    "s0",
    [S0_MID, S0_BOUNDARY],
    ids=["mid-epoch", "epoch-boundary"],
)
def test_resume_batch_stream_matches_uninterrupted(tmp_path, data_root, num_workers, s0):
    steps_a, steps_c, rec_a, rec_c = interrupted_stream(tmp_path, data_root, s0, num_workers)

    expected = steps_a[s0:]  # step s0 之后未中断的延续部分
    assert len(expected) == len(steps_c) == S - s0
    assert expected == steps_c, (
        f"num_workers={num_workers} s0={s0}: resumed per-step window stream "
        "differs from the uninterrupted run"
    )

    # 不重放：续训后提供的第一个 batch 必须是未中断运行中第 (s0+1) 步的
    # 第一个 batch —— 而不是 epoch 开头。
    assert rec_c.log[0] == rec_a.log[s0 * GA], "resume re-served an old batch"
    if s0 == S0_MID:
        assert rec_c.log[0] != rec_a.log[0], "resume restarted at the epoch beginning"


# ---------------------------------------------------------------------------
# 3. stream 是 (seed, epoch, position) 的纯函数：在不同 num_workers
#    之间完全一致
# ---------------------------------------------------------------------------


def test_stream_identical_across_num_workers(tmp_path, data_root):
    rec0, tr0 = run(tmp_path, data_root, S, 0, "nw0")
    rec2, tr2 = run(tmp_path, data_root, S, 2, "nw2")
    assert tr0.global_step == tr2.global_step == S
    steps0 = per_step(rec0.log)
    steps2 = per_step(rec2.log)
    assert len(steps0) == len(steps2) == S
    assert steps0 == steps2, (
        "batch stream must not depend on num_workers (pure function of "
        "seed/epoch/position)"
    )

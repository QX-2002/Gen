#!/usr/bin/env python
"""训练 DNA 因果语言模型（T2T-CHM13 下一碱基预测）。

用法::

    python train_dna_lm.py --config configs/dna_lm_smoke.yaml
    python train_dna_lm.py --config configs/dna_lm_smoke.yaml --resume
    python train_dna_lm.py --config configs/dna_lm_smoke.yaml --resume-from artifacts/checkpoints/<run>/step-000010.pt
    python train_dna_lm.py --config configs/dna_lm_small.yaml --overrides max_steps=50,micro_batch_size=2

集成点（假设来自其他 agent 模块的 API）：

* ``dna_lm.tokenizer.DNATokenizer()``（固定的单碱基词表，暴露
  ``pad_token_id`` / ``unk_token_id`` / ``vocab_size`` / ``encode()`` /
  ``to_dict()``）；为了前向兼容，会优先尝试可选的
  ``build_tokenizer(model_config)`` 钩子。
* ``dna_lm.model.build_model(model_config: dict) -> nn.Module``，其 forward
  为 ``model(input_ids) -> logits | obj.logits``（回退到
  ``CausalDNAModel(DNAConfig.from_dict(...))``）。
* ``dna_lm.training.build_training_loaders(cfg, tokenizer)`` —— 数据
  管线粘合层，内部使用 ``dna_lm.fasta``（流式 FASTA）与
  ``dna_lm.dataset.build_datasets``（确定性划分计划 + 窗口数据集）；
  返回 ``(train_loader, val_loader, test_loader, plan)``。

batch 为 2 元组 ``(input_ids, labels)``，形状为 ``[B, context_length]``
（input = seq[0:C]，target = seq[1:C+1]，PAD 位置在损失中被忽略）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dna_lm.training import (
    TrainingConfig,
    load_yaml_config,
    parse_overrides,
    set_dotted,
    set_seed,
    count_parameters,
    resolve_device,
    resolve_precision,
    warmup_steps_of,
    Trainer,
)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a DNA causal language model (T2T-CHM13 next-base prediction).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", required=True, help="YAML 训练配置文件路径")
    p.add_argument(
        "--resume",
        action="store_true",
        help="从 checkpoint_dir 下最新 checkpoint 恢复训练（配合 --resume-from 可指定具体文件）",
    )
    p.add_argument("--resume-from", default=None, help="显式指定要恢复的 checkpoint 文件路径")
    p.add_argument("--run-name", default=None, help="覆盖配置中的 run_name（日志/checkpoint 子目录名）")
    p.add_argument("--seed", type=int, default=None, help="覆盖随机种子")
    p.add_argument("--max-steps", type=int, default=None, help="覆盖最大训练步数")
    p.add_argument("--device", default=None, help="覆盖设备 (auto|cpu|cuda[:N])")
    p.add_argument("--precision", default=None, help="覆盖精度 (auto|bf16|fp16|fp32)")
    p.add_argument("--micro-batch-size", type=int, default=None, help="覆盖 micro batch size")
    p.add_argument("--eval-batches", type=int, default=None, help="覆盖每次验证的最大 batch 数")
    p.add_argument(
        "--overrides",
        default="",
        help="逗号分隔的 key=value 覆盖，key 支持点号路径，例如 "
        "'max_steps=50,model.hidden_size=128,data.max_train_bases=100000'",
    )
    p.add_argument("--no-tensorboard", action="store_true", help="禁用 TensorBoard 日志")
    return p.parse_args(argv)


def apply_cli_overrides(cfg: TrainingConfig, args: argparse.Namespace) -> None:
    if args.seed is not None:
        cfg.seed = args.seed
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.device is not None:
        cfg.device = args.device
    if args.precision is not None:
        cfg.precision = args.precision
    if args.micro_batch_size is not None:
        cfg.micro_batch_size = args.micro_batch_size
    if args.eval_batches is not None:
        cfg.eval_batches = args.eval_batches
    if args.run_name is not None:
        cfg.run_name = args.run_name
    if args.no_tensorboard:
        cfg.use_tensorboard = False


def _best_effort_manifest(cfg: TrainingConfig) -> Optional[Dict[str, Any]]:
    """尽力而为的 manifest：若已配置，则取自数据集的 manifest 文件。"""
    manifest_path = None
    data = cfg.data or {}
    if isinstance(data, dict):
        manifest_path = data.get("manifest_path") or data.get("manifest")
    if manifest_path:
        p = Path(str(manifest_path))
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return None


def _build_tokenizer(cfg: TrainingConfig):
    """构建单碱基 tokenizer。

    若存在 ``dna_lm.tokenizer.build_tokenizer(model_config)``（前向兼容
    钩子）则优先使用，否则回退到固定词表的
    ``dna_lm.tokenizer.DNATokenizer()``。
    """
    try:
        from dna_lm.tokenizer import build_tokenizer

        return build_tokenizer(dict(cfg.model or {}))
    except (ImportError, AttributeError, TypeError):
        from dna_lm.tokenizer import DNATokenizer

        return DNATokenizer()


def _build_model(model_config: Dict[str, Any]):
    """构建因果 DNA 模型。

    若存在 ``dna_lm.model.build_model(model_config)``（前向兼容钩子）
    则优先使用，否则构造
    ``CausalDNAModel(DNAConfig.from_dict(model_config))``。
    """
    try:
        from dna_lm.model import build_model

        return build_model(dict(model_config or {}))
    except (ImportError, AttributeError, TypeError):
        from dna_lm.model import CausalDNAModel, DNAConfig

        return CausalDNAModel(DNAConfig.from_dict(dict(model_config or {})))


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    raw = load_yaml_config(args.config)
    for k, v in parse_overrides(args.overrides).items():
        set_dotted(raw, k, v)
    cfg = TrainingConfig.from_dict(raw)
    apply_cli_overrides(cfg, args)

    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    precision = resolve_precision(cfg.precision, device)

    # ---- 与其他 agent 模块的集成（延迟导入） ----
    from dna_lm.training import build_training_loaders

    tokenizer = _build_tokenizer(cfg)
    model = _build_model(cfg.model)
    if hasattr(tokenizer, "vocab_size") and hasattr(model, "config"):
        model_vocab = getattr(model.config, "vocab_size", None)
        tokenizer_vocab = tokenizer.vocab_size
        if model_vocab is not None and model_vocab != tokenizer_vocab:
            print(
                f"[warn] model.vocab_size={model_vocab} 与 tokenizer.vocab_size="
                f"{tokenizer_vocab} 不一致",
                file=sys.stderr,
            )

    try:
        train_loader, val_loader, test_loader, plan = build_training_loaders(cfg, tokenizer)
    except ImportError as e:
        print(
            f"[error] 无法导入数据管线模块 (dna_lm.fasta / dna_lm.dataset)：{e}\n"
            "这些模块由其他实现任务负责；请先完成它们再运行训练。",
            file=sys.stderr,
        )
        return 2
    n_train = len(train_loader.dataset) if hasattr(train_loader, "dataset") else None
    print(
        f"  数据          : {len(train_loader.dataset):,} 个训练窗口"
        f" / {len(val_loader.dataset):,} 个验证窗口 / {len(test_loader.dataset):,} 个测试窗口"
    )

    total_p, trainable_p = count_parameters(model)
    print("=" * 72)
    print("DNA LM 训练配置")
    print(f"  设备          : {device}  (精度: {precision})")
    print(f"  模型参数量    : {total_p:,} (可训练 {trainable_p:,})")
    print(f"  训练步数      : {cfg.max_steps}  (warmup {warmup_steps_of(cfg)} 步, {cfg.scheduler})")
    print(
        f"  micro batch   : {cfg.micro_batch_size}  x 累积 {cfg.gradient_accumulation_steps} "
        f"= effective {cfg.effective_batch_size}"
    )
    print(
        f"  每步 token 数 : ~{cfg.effective_batch_size * cfg.context_length:,} "
        f"(context_length={cfg.context_length})"
    )
    print("=" * 72)

    trainer = Trainer(
        model,
        tokenizer,
        train_loader,
        val_loader,
        config=cfg,
        device=device,
        manifest=plan or _best_effort_manifest(cfg),
    )

    resume_path = args.resume_from or (None if not args.resume else None)
    if args.resume_from or args.resume:
        ckpt, used_path = trainer.load_checkpoint(resume_path)
        ckpt_step = int(ckpt.get("global_step", 0))
        print(
            f"[resume] 从 {used_path} 恢复：global_step={ckpt_step}, "
            f"epoch={ckpt.get('epoch', 0)}, tokens_seen={ckpt.get('tokens_seen', 0)}"
        )
        if ckpt_step >= cfg.max_steps:
            print(
                f"[warn] checkpoint 的 global_step={ckpt_step} 已 >= max_steps="
                f"{cfg.max_steps}，不会再有新的训练步。",
                file=sys.stderr,
            )

    summary = trainer.train()
    print("\n训练完成：")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"  日志目录      : {trainer.run_dir}")
    print(f"  checkpoint 目录: {trainer.cp_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

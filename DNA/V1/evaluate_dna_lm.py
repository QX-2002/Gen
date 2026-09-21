#!/usr/bin/env python
"""评估训练好的 DNA LM checkpoint：CE / PPL / accuracy / 逐碱基
（A/C/G/T/N）accuracy 与 loss、参数量以及推理吞吐。

用法::

    python evaluate_dna_lm.py --checkpoint artifacts/checkpoints/<run>/step-001000.pt
    python evaluate_dna_lm.py --config configs/dna_lm_small.yaml \\
        --checkpoint artifacts/checkpoints/<run>/latest.pt --split test
    python evaluate_dna_lm.py --checkpoint ... --split val --limit-batches 10

checkpoint 内嵌了完整的训练配置（包括模型配置与 tokenizer），因此
``--config`` 是可选的：它仅用于*覆盖* data / evaluation 设置
（例如 manifest 路径或 eval_batches）。

假设来自其他 agent 模块的 API（与 ``train_dna_lm.py`` 相同）：

* ``dna_lm.tokenizer.DNATokenizer.from_dict(state)``（优先恢复
  checkpoint 的 tokenizer dict）或 ``build_tokenizer(model_config)``。
* ``dna_lm.model.build_model(model_config: dict) -> nn.Module``
  （回退到 ``CausalDNAModel(DNAConfig.from_dict(...))``）。
* ``dna_lm.training.build_training_loaders(cfg, tokenizer)``，其内部
  使用 ``dna_lm.fasta`` + ``dna_lm.dataset.build_datasets`` 生成
  ``(train_loader, val_loader, test_loader, plan)``。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from dna_lm.training import (
    TrainingConfig,
    evaluate,
    load_yaml_config,
    resolve_device,
    resolve_precision,
    set_seed,
    tokenizer_from_checkpoint,
)

# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """在 ``base`` 之上递归合并 ``override``（override 优先）。"""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _build_model(model_config: Dict[str, Any]):
    """构建因果 DNA 模型（优先 ``dna_lm.model.build_model``，回退到
    ``CausalDNAModel(DNAConfig.from_dict(...))``）。"""
    try:
        from dna_lm.model import build_model

        return build_model(dict(model_config or {}))
    except (ImportError, AttributeError, TypeError):
        from dna_lm.model import CausalDNAModel, DNAConfig

        return CausalDNAModel(DNAConfig.from_dict(dict(model_config or {})))


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("format") != "dna_lm_checkpoint":
        raise ValueError(f"{path} 不是有效的 dna_lm checkpoint（format=dna_lm_checkpoint）")
    return ckpt


def _pretty_int(x) -> str:
    return f"{x:,}" if isinstance(x, (int, float)) else str(x)


def print_metrics(metrics: Dict[str, Any]) -> None:
    print("-" * 72)
    print(f"评估 split: {metrics.get('split')}   batch 数: {metrics.get('n_batches')}   "
          f"有效 token 数: {_pretty_int(metrics.get('n_tokens'))}")
    if metrics.get("empty"):
        print("  (该 split 没有可评估的有效 token)")
        return
    print(f"  cross-entropy : {metrics.get('mean_ce')}")
    print(f"  perplexity    : {metrics.get('perplexity')}")
    print(f"  accuracy      : {metrics.get('accuracy')}")
    base_acc = metrics.get("base_accuracy") or {}
    base_loss = metrics.get("base_loss") or {}
    base_cnt = metrics.get("base_counts") or {}
    print("  base 分组 accuracy / loss / counts:")
    for b in "ACGTN":
        a = base_acc.get(b)
        l = base_loss.get(b)
        c = base_cnt.get(b)
        a_s = "n/a" if a is None else f"{a:.4f}"
        l_s = "n/a" if l is None else f"{l:.4f}"
        c_s = "n/a" if c is None else str(c)
        print(f"    {b}: acc={a_s}  loss={l_s}  n={c_s}")
    if metrics.get("num_parameters") is not None:
        print(f"  参数量        : {_pretty_int(metrics.get('num_parameters'))} "
              f"(可训练 {_pretty_int(metrics.get('trainable_parameters'))})")
    print(f"  推理吞吐      : {metrics.get('tokens_per_second')} tokens/s "
          f"(elapsed {metrics.get('elapsed_s')}s)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="评估 DNA LM checkpoint：CE / PPL / accuracy / 碱基分组 / 参数量 / 吞吐。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None, help="可选 YAML 配置（覆盖 checkpoint 内嵌配置的 data/eval 设置）")
    p.add_argument("--checkpoint", required=True, help="checkpoint 文件路径 (.pt)")
    p.add_argument(
        "--split",
        default="test",
        choices=["train", "val", "validation", "test"],
        help="评估哪个数据划分（validation 等价于 val）",
    )
    p.add_argument("--limit-batches", type=int, default=None, help="最多评估的 batch 数")
    p.add_argument("--device", default=None, help="覆盖设备 (auto|cpu|cuda[:N])")
    p.add_argument("--precision", default=None, help="评估精度 (fp32|bf16|fp16)")
    p.add_argument("--seed", type=int, default=None, help="覆盖随机种子（用于确定性验证窗口）")
    p.add_argument("--output", default=None, help="JSON 结果输出路径（默认 artifacts/eval/<name>_<split>.json）")
    p.add_argument(
        "--overrides",
        default="",
        help="逗号分隔 key=value 覆盖（点号路径），如 'data.max_test_bases=100000,eval_batches=5'",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    split = "val" if args.split == "validation" else args.split

    ckpt = _load_checkpoint(Path(args.checkpoint))
    embedded = ckpt.get("config") or {}
    yaml_cfg = load_yaml_config(args.config) if args.config else {}
    merged = deep_merge(embedded, yaml_cfg)
    for k, v in _parse_overrides_simple(args.overrides).items():
        _set_dotted_simple(merged, k, v)
    cfg = TrainingConfig.from_dict(merged)
    if args.split:
        cfg.extra["eval_split"] = args.split
    if args.seed is not None:
        cfg.seed = args.seed
    if args.device is not None:
        cfg.device = args.device

    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    eval_precision = resolve_precision(args.precision or cfg.eval_precision, device)

    # ---- 与其他 agent 模块的集成（延迟导入） ----
    try:
        from dna_lm.training import build_training_loaders
    except ImportError as e:
        print(f"[error] 无法导入 dna_lm.training：{e}", file=sys.stderr)
        return 2

    model = _build_model(merged.get("model") or {})
    try:
        missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if missing or unexpected:
            print(
                f"[warn] checkpoint 与模型结构不完全匹配: missing={missing[:5]}..., "
                f"unexpected={unexpected[:5]}...",
                file=sys.stderr,
            )
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
    except RuntimeError as e:
        print(f"[warn] 严格加载失败，改用非严格模式: {e}", file=sys.stderr)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(device)
    model.eval()

    tokenizer = tokenizer_from_checkpoint(ckpt)
    if tokenizer is None:
        print("[error] 无法从 checkpoint 恢复 tokenizer（需要 dna_lm.tokenizer 模块可用）", file=sys.stderr)
        return 2

    try:
        train_loader, val_loader, test_loader, _ = build_training_loaders(cfg, tokenizer)
    except ImportError as e:
        print(
            f"[error] 无法导入数据管线模块 (dna_lm.fasta / dna_lm.dataset)：{e}\n"
            "这些模块由其他实现任务负责；请先完成它们再运行评估。",
            file=sys.stderr,
        )
        return 2
    loader = {"train": train_loader, "val": val_loader, "test": test_loader}[split]

    print(f"加载 checkpoint: {args.checkpoint}  (global_step={ckpt.get('global_step')})")
    print(f"设备: {device}   评估精度: {eval_precision}")

    metrics = evaluate(
        model,
        loader,
        tokenizer,
        device=device,
        precision=eval_precision,
        max_batches=args.limit_batches or cfg.eval_batches,
        split=split,
        include_params=True,
    )
    metrics["checkpoint"] = str(Path(args.checkpoint))
    metrics["global_step"] = ckpt.get("global_step")
    metrics["timestamp"] = time.time()

    print_metrics(metrics)

    # ---- 输出产物 ----
    run_name = (cfg.run_name or Path(args.checkpoint).parent.name or "dna_lm")
    out_dir = Path("artifacts/eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path = out_dir / f"{run_name}_{split}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"结果已写入: {out_path}")

    # 追加到累积的 eval 日志
    with open(out_dir / "eval_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(metrics, ensure_ascii=False, default=str) + "\n")
    return 0


def _parse_overrides_simple(spec: str) -> Dict[str, Any]:
    from dna_lm.training import parse_overrides

    return parse_overrides(spec)


def _set_dotted_simple(config: Dict[str, Any], key: str, value: Any) -> None:
    from dna_lm.training import set_dotted

    set_dotted(config, key, value)


if __name__ == "__main__":
    sys.exit(main())

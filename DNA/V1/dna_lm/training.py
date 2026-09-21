"""DNA 因果语言模型的训练 / 评估引擎。

本模块刻意只做 *engine*：它接收已经构建好的 ``model``、``tokenizer`` 和
``DataLoader`` 对象，并运行训练 / 评估机制（AdamW + 带 warmup 的 cosine、
梯度累积与裁剪、自动 bf16/fp16/fp32 精度、支持断点续训的原子 checkpoint、
可配置的 step checkpoint 轮换、带原子 ``best.pt`` 的最佳验证 CE 跟踪、
JSONL / CSV / TensorBoard 日志、next-base 指标）。

它不在模块作用域导入 ``dna_lm.tokenizer`` / ``dna_lm.dataset`` /
``dna_lm.model``，因此可以用轻量替身进行测试。入口脚本
``train_dna_lm.py`` 和 ``evaluate_dna_lm.py`` 负责与这些模块的集成
（其确切假设的 API 见这些脚本的 docstring）。

约定 / API 假设（为集成方记录）：

* DataLoader 产出的 batch 是 dict，键为
  ``input_ids`` [B, L]、``labels`` [B, L]（input=seq[0:L], target=seq[1:L+1]），
  以及可选的 ``attention_mask`` [B, L]（1 = 有效，0 = pad）。
  为增强健壮性，也接受普通元组 ``(input_ids, labels)`` /
  ``(input_ids, labels, mask)`` 以及 “full window” 约定
  （``input_ids`` 长度为 L+1，labels 由右移一位导出）。
* ``model(input_ids, attention_mask=...)`` 返回原始张量或暴露 ``.logits``
  的对象（HF 风格）。损失根据 logits *在本地* 计算，以确保训练与评估指标
  始终一致。
* ``tokenizer`` 暴露 ``pad_id``、``unk_id``、``vocab_size``、``encode()``
  和 ``to_dict()``（确切要求见 ``serialize_tokenizer`` /
  ``tokenizer_from_checkpoint``）。
"""
from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import random
import shutil
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

try:  # torch >= 2.0: torch.amp.GradScaler；更早版本: torch.cuda.amp.GradScaler
    from torch.amp import GradScaler as _AmpGradScaler
    _GRAD_SCALER = _AmpGradScaler
except Exception:  # pragma: no cover
    try:
        from torch.cuda.amp import GradScaler as _CudaGradScaler
        _GRAD_SCALER = _CudaGradScaler
    except Exception:  # pragma: no cover
        _GRAD_SCALER = None

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

_INT_FIELDS = {
    "seed", "warmup_steps", "micro_batch_size", "gradient_accumulation_steps",
    "max_steps", "max_epochs", "eval_interval", "eval_batches", "save_interval",
    "log_interval", "num_workers", "keep_last_checkpoints", "milestone_interval",
}
_FLOAT_FIELDS = {
    "learning_rate", "weight_decay", "eps", "warmup_ratio", "min_lr_ratio",
    "gradient_clip_norm", "min_free_disk_gb", "max_unk_ratio",
}
_BOOL_FIELDS = {"decay_bias", "decay_norms", "use_tensorboard", "log_csv"}


def _as_bool(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def _coerce(v: Any, name: str) -> Any:
    if v is None:
        return None
    if name == "betas":
        return tuple(float(x) for x in v)
    if name in _INT_FIELDS:
        return int(v)
    if name in _FLOAT_FIELDS:
        return float(v)
    if name in _BOOL_FIELDS:
        return _as_bool(v)
    return v


@dataclass
class TrainingConfig:
    """扁平化的训练配置；未知的 YAML 键会进入 ``extra``。

    ``model`` 和 ``data`` 是不透明 dict，会原样传给其他 agent 负责的
    model / dataset 构建器。
    """

    seed: int = 42
    optimizer: str = "adamw"
    learning_rate: float = 3.0e-4
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    warmup_ratio: float = 0.02          # 用作 warmup 的 max_steps 比例
    warmup_steps: int = 0               # 显式 warmup；> 0 时覆盖 ratio
    scheduler: str = "cosine"           # cosine | linear | constant
    min_lr_ratio: float = 0.0           # cosine / linear 衰减的下限
    gradient_clip_norm: float = 1.0
    micro_batch_size: int = 8
    gradient_accumulation_steps: int = 8
    precision: str = "auto"             # auto | bf16 | fp16 | fp32
    eval_precision: str = "fp32"        # 评估使用的精度
    max_steps: int = 1000
    max_epochs: int = 0                 # 0 = 不限制（在 max_steps 处停止）
    eval_interval: int = 100
    eval_batches: Optional[int] = None  # 限制验证 batch 数（None = 全部）
    save_interval: int = 100
    log_interval: int = 1
    num_workers: int = 2
    # checkpoint 轮换：保留 ``keep_last_checkpoints`` 个最新的 step
    # checkpoint，外加每 ``milestone_interval`` 步一个 milestone checkpoint
    # （正倍数）。``latest.pt`` 和 ``best.pt`` 永远不会被删除。
    # ``keep_last_checkpoints <= 0`` 关闭轮换（保留每个 step checkpoint，
    # 即历史行为）；``milestone_interval <= 0`` 关闭 milestone 保留。
    keep_last_checkpoints: int = 5
    milestone_interval: int = 10000
    device: str = "auto"                # auto | cpu | cuda[:N]
    checkpoint_dir: str = "artifacts/checkpoints"
    log_dir: str = "artifacts/logs"
    run_name: Optional[str] = None
    use_tensorboard: bool = True
    log_csv: bool = True
    min_free_disk_gb: float = 1.0       # 低于此值则中止保存 checkpoint
    max_unk_ratio: float = 0.05         # 高于此 UNK 比例则中止训练
    decay_bias: bool = False            # 将 bias 放入 weight-decay 分组
    decay_norms: bool = False           # 将 LayerNorm 权重放入 decay 分组

    # 透传块（对引擎不透明）
    model: Dict[str, Any] = field(default_factory=dict)
    data: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def effective_batch_size(self) -> int:
        return self.micro_batch_size * self.gradient_accumulation_steps

    @property
    def context_length(self) -> int:
        return int(
            self.model.get("context_length")
            or self.data.get("context_length")
            or 512
        )

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "TrainingConfig":
        d = dict(d or {})
        # 允许可选的嵌套 "training:" 块
        if isinstance(d.get("training"), dict):
            nested = d.pop("training")
            for k, v in nested.items():
                d.setdefault(k, v)
        known = {f.name for f in dataclasses.fields(cls)}
        kwargs: Dict[str, Any] = {}
        extra: Dict[str, Any] = {}
        for k, v in d.items():
            if k in known:
                kwargs[k] = _coerce(v, k)
            elif k == "model" and isinstance(v, dict):
                kwargs["model"] = v
            elif k == "data" and isinstance(v, dict):
                kwargs["data"] = v
            else:
                extra[k] = v
        cfg = cls(**kwargs)
        cfg.extra = extra
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        return d

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {self.max_steps}")
        if self.micro_batch_size <= 0 or self.gradient_accumulation_steps <= 0:
            raise ValueError("micro_batch_size / gradient_accumulation_steps must be > 0")
        if self.warmup_ratio < 0.0 or self.warmup_ratio > 1.0:
            raise ValueError(f"warmup_ratio must be in [0, 1], got {self.warmup_ratio}")
        if self.scheduler not in ("cosine", "linear", "constant"):
            raise ValueError(f"unsupported scheduler '{self.scheduler}'")
        if self.keep_last_checkpoints < 0:
            raise ValueError(
                f"keep_last_checkpoints must be >= 0 (0 = disable rotation), "
                f"got {self.keep_last_checkpoints}"
            )
        if self.milestone_interval < 0:
            raise ValueError(
                f"milestone_interval must be >= 0 (0 = disable milestone "
                f"retention), got {self.milestone_interval}"
            )


def load_yaml_config(path: Union[str, Path]) -> Dict[str, Any]:
    import yaml

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件 {path} 顶层必须是 YAML 映射 (dict), got {type(data)}")
    return data


def set_dotted(config: Dict[str, Any], dotted_key: str, value: Any) -> None:
    """设置 ``config[dotted_key]``，其中 ``dotted_key`` 可包含点号
    （例如 ``model.hidden_size=128``）。"""
    parts = dotted_key.split(".")
    cur = config
    for p in parts[:-1]:
        nxt = cur.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[p] = nxt
        cur = nxt
    cur[parts[-1]] = value


def parse_overrides(spec: str) -> Dict[str, Any]:
    """将 ``"k1=v1,k2=v2"``（键可带点号）解析为 dict，并对标量做类型转换。
    不带 '=' 的值会成为 ``True``。"""
    out: Dict[str, Any] = {}
    if not spec:
        return out
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "=" in token:
            k, v = token.split("=", 1)
            out[k.strip()] = _coerce_scalar(v.strip())
        else:
            out[token] = True
    return out


def _coerce_scalar(v: str) -> Any:
    v = v.strip()
    low = v.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "null", "~"):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


# ---------------------------------------------------------------------------
# 设备 / 精度辅助函数
# ---------------------------------------------------------------------------

def resolve_device(device: str) -> torch.device:
    if device in ("", "auto", "auto:0", None):
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    return torch.device(device)


def is_bf16_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    fn = getattr(torch.cuda, "is_bf16_supported", None)
    if fn is not None:
        try:
            return bool(fn())
        except Exception:
            pass
    # 现代构建（包括 ROCm/DCU HIP 构建）支持 bf16。
    return True


def _fp16_autocast_works(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        x = torch.randn(16, 16, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            y = (x @ x.t()).float()
        return bool(torch.isfinite(y).all().item())
    except Exception:
        return False


def _grad_scaler_works(device: torch.device) -> bool:
    """探测 GradScaler（fp16 loss scaling）在该设备/软件栈上是否产生有限梯度。
    部分 ROCm/DCU (Hygon) HIP 构建会在 ``unscale_`` 中产生 NaN；这种情况下
    fp16 仍可在不做 loss scaling 的情况下使用。"""
    if _GRAD_SCALER is None:
        return False
    try:
        lin = nn.Linear(8, 8).to(device)
        opt = AdamW(lin.parameters(), lr=1e-3)
        scaler = _GRAD_SCALER("cuda", enabled=True)
        x = torch.randn(4, 8, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = lin(x).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(lin.parameters(), 1.0)
        return bool(torch.isfinite(gn).item())
    except Exception:
        return False


def resolve_precision(precision: str, device: torch.device) -> str:
    """将请求的精度解析为实际使用的精度。

    ``auto``（或规范别名 ``bf16_if_supported_else_fp16_else_fp32``）
    -> 若支持则为 bf16，否则若 autocast 可用则为 fp16，否则为 fp32。
    CPU 从不使用混合精度。
    """
    precision = (precision or "auto").lower()
    if precision == "bf16_if_supported_else_fp16_else_fp32":
        precision = "auto"
    if precision not in ("auto", "bf16", "fp16", "fp32"):
        raise ValueError(
            f"unsupported precision '{precision}' "
            "(auto|bf16|fp16|fp32|bf16_if_supported_else_fp16_else_fp32)"
        )
    if device.type != "cuda":
        return "fp32"
    if precision == "auto":
        if is_bf16_supported(device):
            return "bf16"
        if _fp16_autocast_works(device):
            return "fp16"
        return "fp32"
    if precision == "bf16" and not is_bf16_supported(device):
        print(f"[warn] bf16 not supported on {device}, falling back to fp16/fp32")
        return "fp16" if _fp16_autocast_works(device) else "fp32"
    if precision == "fp16" and not _fp16_autocast_works(device):
        print(f"[warn] fp16 autocast not usable on {device}, falling back to fp32")
        return "fp32"
    return precision


def autocast_ctx(device: torch.device, precision: str):
    if device.type == "cuda" and precision in ("bf16", "fp16"):
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 优化器 / scheduler
# ---------------------------------------------------------------------------

_NORM_NAME_MARKERS = ("norm", "layernorm", "layer_norm", "ln.weight")


def _is_norm_param(name: str) -> bool:
    low = name.lower()
    return any(m in low for m in _NORM_NAME_MARKERS)


def build_optimizer(model: nn.Module, cfg: TrainingConfig) -> torch.optim.Optimizer:
    if cfg.optimizer.lower() != "adamw":
        raise ValueError(
            f"不支持的优化器 '{cfg.optimizer}'（当前仅支持 adamw）"
        )
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            (not cfg.decay_bias and name.endswith(".bias"))
            or (not cfg.decay_norms and _is_norm_param(name))
            or p.ndim < 2
        ):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": cfg.weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return AdamW(groups, lr=cfg.learning_rate, betas=tuple(cfg.betas), eps=cfg.eps)


def warmup_steps_of(cfg: TrainingConfig) -> int:
    if cfg.warmup_steps and cfg.warmup_steps > 0:
        return int(cfg.warmup_steps)
    return int(round(cfg.warmup_ratio * cfg.max_steps))


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainingConfig, total_steps: int
) -> LambdaLR:
    """带线性 warmup 的 cosine 调度（也支持 linear / constant）。

    Warmup：lr 在 ``warmup_steps`` 内线性升到 base。
    Cosine：在 ``total_steps - warmup_steps`` 内从 base 衰减到
    ``min_lr_ratio * base``。
    """
    warmup = warmup_steps_of(cfg)
    total = max(int(total_steps), 1)
    kind = cfg.scheduler.lower()
    min_ratio = float(cfg.min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if kind == "constant":
            return 1.0
        if total <= warmup:
            return 1.0
        progress = (step - warmup) / max(total - warmup, 1)
        progress = min(max(progress, 0.0), 1.0)
        if kind == "linear":
            return min_ratio + (1.0 - min_ratio) * (1.0 - progress)
        # cosine
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# batch 处理
# ---------------------------------------------------------------------------

def _as_tensor(v: Any, device: torch.device) -> torch.Tensor:
    if isinstance(v, torch.Tensor):
        return v.to(device)
    return torch.as_tensor(v, device=device)


def prepare_batch(
    batch: Any, device: torch.device, pad_id: int
) -> Dict[str, Any]:
    """将 DataLoader batch 规范化为 ``device`` 上的张量。

    接受的形状：
      * 含 ``input_ids`` 的 dict（可选 ``labels``、``attention_mask``）
      * 元组/列表 ``(input_ids, labels)`` 或 ``(input_ids, labels, mask)``
      * “full window” 约定：只有长度为 L+1 的 ``input_ids``，
        labels 由右移一位导出。

    返回一个 dict，包含 ``input_ids``、``labels``、``attention_mask``、
    ``valid_mask``、``ignore_index`` 和 ``n_tokens``（有效、非 pad 的 token）。
    """
    if isinstance(batch, dict):
        d = dict(batch)
    elif isinstance(batch, (tuple, list)):
        if len(batch) == 2:
            d = {"input_ids": batch[0], "labels": batch[1]}
        elif len(batch) == 3:
            d = {"input_ids": batch[0], "labels": batch[1], "attention_mask": batch[2]}
        else:
            raise ValueError(f"无法解析 DataLoader batch 元组，长度 {len(batch)}")
    else:
        raise ValueError(
            f"无法解析 DataLoader batch（期望 dict 或 (input_ids, labels) 元组）, got {type(batch)}"
        )

    input_ids = _as_tensor(d["input_ids"], device)
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids 应为 [B, L] 2D 张量, got shape {tuple(input_ids.shape)}")
    input_ids = input_ids.long()

    labels = d.get("labels")
    if labels is None:
        if input_ids.size(-1) < 2:
            raise ValueError(
                "batch 缺少 labels 且 input_ids 长度 < 2，无法派生 target（dataset 应提供 input/target 对）"
            )
        labels = input_ids[:, 1:]
        input_ids = input_ids[:, :-1]
    labels = _as_tensor(labels, device).long()

    if input_ids.size(-1) != labels.size(-1):
        raise ValueError(
            f"input_ids 与 labels 最后一维不一致: {input_ids.size(-1)} vs {labels.size(-1)}"
        )

    attention_mask = d.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    else:
        attention_mask = _as_tensor(attention_mask, device)

    use_neg100 = bool((labels == -100).any().item())
    valid_mask = (labels != pad_id) & (labels != -100)
    ignore_index = -100 if use_neg100 else int(pad_id)
    n_tokens = int(valid_mask.sum().item())
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "valid_mask": valid_mask,
        "ignore_index": ignore_index,
        "n_tokens": n_tokens,
    }


def extract_logits(outputs: Any) -> torch.Tensor:
    if isinstance(outputs, torch.Tensor):
        return outputs
    if hasattr(outputs, "logits"):
        return outputs.logits
    raise TypeError(
        f"模型输出无法解析：期望 tensor 或含 .logits 属性的对象, got {type(outputs)}"
    )


def compute_loss(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="mean",
    )


def tokenizer_pad_id(tokenizer: Any) -> int:
    """解析 pad token id，接受 ``pad_token_id``（HF/我们的风格）或
    ``pad_id``；默认词表中 [PAD] = 0。"""
    for attr in ("pad_token_id", "pad_id"):
        try:
            v = getattr(tokenizer, attr)
            if v is not None:
                return int(v)
        except Exception:
            pass
    return 0


def tokenizer_unk_id(tokenizer: Any) -> int:
    """解析 unk token id（``unk_token_id`` 或 ``unk_id``）；默认 3。"""
    for attr in ("unk_token_id", "unk_id"):
        try:
            v = getattr(tokenizer, attr)
            if v is not None:
                return int(v)
        except Exception:
            pass
    return 3


def tokenizer_base_ids(tokenizer: Any) -> Dict[str, int]:
    """将碱基字符 A/C/G/T/N 映射到 token id。

    优先使用 ``base_token_ids`` 属性（我们的 tokenizer 提供它），
    其次通过 ``tokenizer.encode('A')`` 等派生 id，最后回退到
    默认词表布局 [PAD,BOS,EOS,UNK,A,C,G,T,N] -> A=4 C=5 G=6 T=7 N=8。
    """
    try:
        ids = getattr(tokenizer, "base_token_ids")
        if isinstance(ids, (list, tuple)) and len(ids) == 5:
            return {b: int(i) for b, i in zip("ACGTN", ids)}
    except Exception:
        pass
    base_ids: Dict[str, int] = {}
    try:
        for b in "ACGTN":
            toks = tokenizer.encode(b)
            if isinstance(toks, torch.Tensor):
                toks = toks.tolist()
            if toks:
                base_ids[b] = int(toks[0])
        if len(base_ids) == 5:
            return base_ids
    except Exception:
        pass
    return {"A": 4, "C": 5, "G": 6, "T": 7, "N": 8}


def _forward_model(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    """若签名接受 ``attention_mask``（或 ``**kwargs``），则调用
    ``model(input_ids, attention_mask=...)``，否则调用 ``model(input_ids)``。

    我们自己的 ``CausalDNAModel`` 通过 loss 的 ignore_index 忽略 padding，
    不接受 ``attention_mask``，因此这样可让两种风格都能工作。
    """
    sig = getattr(_forward_model, "_sig", None)
    if sig is None:
        import inspect

        try:
            sig = inspect.signature(model.forward)
        except (TypeError, ValueError):
            sig = None
        _forward_model._sig = sig
    accepts_mask = False
    if sig is not None:
        params = sig.parameters
        accepts_mask = (
            "attention_mask" in params
            or any(p.kind == p.VAR_KEYWORD for p in params.values())
        )
    if accepts_mask:
        return model(input_ids, attention_mask=attention_mask)
    return model(input_ids)


# ---------------------------------------------------------------------------
# 评估指标
# ---------------------------------------------------------------------------

def evaluate(
    model: nn.Module,
    dataloader,
    tokenizer: Any,
    *,
    device: Optional[torch.device] = None,
    precision: str = "fp32",
    max_batches: Optional[int] = None,
    split: str = "eval",
    desc: str = "eval",
    include_params: bool = True,
) -> Dict[str, Any]:
    """在 ``dataloader`` 上评估 next-base 预测。

    返回 CE、防溢出的 perplexity、总体 accuracy、各碱基
    (A/C/G/T/N) 的 accuracy / loss / 计数、吞吐量以及（可选的）
    参数数量。
    """
    device = device or next(model.parameters()).device
    device = torch.device(device)
    if next(model.parameters()).device != device:
        # 移动模型（幂等，对评估只读）
        model = model.to(device)
    pad_id = tokenizer_pad_id(tokenizer)
    base_ids = tokenizer_base_ids(tokenizer)
    bases = "ACGTN"

    model.eval()
    n_batches = 0
    n_tokens = 0
    ce_sum = 0.0
    correct = 0
    base_total = {b: 0 for b in bases}
    base_correct = {b: 0 for b in bases}
    base_ce = {b: 0.0 for b in bases}

    t0 = time.time()
    with torch.no_grad():
        for batch in dataloader:
            if max_batches is not None and n_batches >= max_batches:
                break
            pb = prepare_batch(batch, device, pad_id)
            if pb["n_tokens"] == 0:
                n_batches += 1
                continue
            with autocast_ctx(device, precision):
                outputs = _forward_model(model, pb["input_ids"], pb["attention_mask"])
            logits = extract_logits(outputs).float()  # 上转以保证指标稳定性
            ce_none = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                pb["labels"].reshape(-1),
                reduction="none",
            ).reshape(logits.shape[:-1])
            valid = pb["valid_mask"]
            ce_sum += float((ce_none * valid).sum().item())
            n_tokens += pb["n_tokens"]
            preds = logits.argmax(dim=-1)
            eq = (preds == pb["labels"]) & valid
            correct += int(eq.sum().item())
            for b in bases:
                m = valid & (pb["labels"] == base_ids[b])
                if bool(m.any().item()):
                    base_total[b] += int(m.sum().item())
                    base_correct[b] += int((eq & m).sum().item())
                    base_ce[b] += float((ce_none * m).sum().item())
            n_batches += 1
    elapsed = max(time.time() - t0, 1e-9)

    if n_tokens == 0:
        metrics: Dict[str, Any] = {
            "split": split, "n_batches": n_batches, "n_tokens": 0,
            "mean_ce": None, "perplexity": None, "accuracy": None,
            "base_accuracy": {b: None for b in bases},
            "base_loss": {b: None for b in bases},
            "base_counts": {b: 0 for b in bases},
            "elapsed_s": round(elapsed, 4),
            "tokens_per_second": 0.0,
            "empty": True,
        }
        if include_params:
            total_p, trainable_p = count_parameters(model)
            metrics["num_parameters"] = total_p
            metrics["trainable_parameters"] = trainable_p
        return metrics

    mean_ce = ce_sum / n_tokens
    # 防溢出的 perplexity（在 exp 前对 CE 做 clamp）
    ppl = math.exp(min(mean_ce, 100.0))
    acc = correct / n_tokens
    base_accuracy = {
        b: (base_correct[b] / base_total[b]) if base_total[b] else None for b in bases
    }
    base_loss = {
        b: (base_ce[b] / base_total[b]) if base_total[b] else None for b in bases
    }

    metrics = {
        "split": split,
        "n_batches": n_batches,
        "n_tokens": n_tokens,
        "mean_ce": round(mean_ce, 6),
        "perplexity": round(ppl, 6),
        "accuracy": round(acc, 6),
        "base_accuracy": {b: (round(v, 6) if v is not None else None) for b, v in base_accuracy.items()},
        "base_loss": {b: (round(v, 6) if v is not None else None) for b, v in base_loss.items()},
        "base_counts": {b: base_total[b] for b in bases},
        "elapsed_s": round(elapsed, 4),
        "tokens_per_second": round(n_tokens / elapsed, 2),
        "empty": False,
    }
    if include_params:
        total_p, trainable_p = count_parameters(model)
        metrics["num_parameters"] = total_p
        metrics["trainable_parameters"] = trainable_p
    return metrics


# ---------------------------------------------------------------------------
# 日志器
# ---------------------------------------------------------------------------

class JsonlLogger:
    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")

    def log(self, record: Dict[str, Any]) -> None:
        self._f.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


class CsvLogger:
    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8", newline="")
        self._writer = csv.writer(self._f)
        self._header: Optional[List[str]] = None

    def log(self, record: Dict[str, Any]) -> None:
        keys = list(record.keys())
        if self._header is None:
            self._header = keys
            self._writer.writerow(self._header)
            self._f.flush()
        row = [record.get(k, "") for k in self._header]
        self._writer.writerow(row)
        self._f.flush()

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


class TensorBoardLogger:
    def __init__(self, logdir: Union[str, Path], enabled: bool = True):
        self.enabled = enabled and enabled
        self.writer = None
        if not self.enabled:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=str(logdir))
        except Exception as e:  # pragma: no cover
            print(f"[warn] TensorBoard 不可用，跳过: {e}")
            self.enabled = False

    def log_scalars(self, scalars: Dict[str, float], step: int) -> None:
        if not self.enabled or self.writer is None:
            return
        for k, v in scalars.items():
            if v is None:
                continue
            try:
                self.writer.add_scalar(k, float(v), step)
            except Exception:
                pass

    def close(self) -> None:
        if self.writer is not None:
            try:
                self.writer.close()
            except Exception:
                pass


class RunLogger:
    """将每条记录写入 JSONL，并同步到 CSV / TensorBoard。"""

    def __init__(self, run_dir: Union[str, Path], cfg: TrainingConfig):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = JsonlLogger(self.run_dir / "train_log.jsonl")
        self.csv = CsvLogger(self.run_dir / "train_log.csv") if cfg.log_csv else None
        self.tb = TensorBoardLogger(self.run_dir / "tensorboard", cfg.use_tensorboard)

    def log(self, record: Dict[str, Any]) -> None:
        self.jsonl.log(record)
        if self.csv is not None:
            self.csv.log(record)

    def log_scalars(self, scalars: Dict[str, float], step: int) -> None:
        if self.tb is not None:
            self.tb.log_scalars(scalars, step)

    def close(self) -> None:
        self.jsonl.close()
        if self.csv is not None:
            self.csv.close()
        if self.tb is not None:
            self.tb.close()


# ---------------------------------------------------------------------------
# tokenizer 序列化
# ---------------------------------------------------------------------------

def serialize_tokenizer(tokenizer: Any) -> Dict[str, Any]:
    """优先使用 ``tokenizer.to_dict()``；回退到 JSON 安全的 ``vars()``。"""
    if hasattr(tokenizer, "to_dict"):
        try:
            state = tokenizer.to_dict()
            if isinstance(state, dict):
                return {"type": type(tokenizer).__name__, "state": state}
        except Exception:
            pass
    state = {}
    for k, v in vars(tokenizer).items():
        if isinstance(v, (str, int, float, bool, list, dict, type(None))):
            state[k] = v
    return {"type": type(tokenizer).__name__, "state": state}


def tokenizer_from_checkpoint(ckpt: Dict[str, Any]):
    """从 checkpoint 重建 tokenizer。

    依次尝试：
      1. ``dna_lm.tokenizer.DNATokenizer.from_dict(state)``
      2. ``dna_lm.tokenizer.build_tokenizer(config)``
    若两条路径都不可用则返回 ``None``。
    """
    spec = ckpt.get("tokenizer")
    state = spec.get("state") if isinstance(spec, dict) else None
    cfg = ckpt.get("config", {})
    try:
        from dna_lm.tokenizer import DNATokenizer

        if state and hasattr(DNATokenizer, "from_dict"):
            return DNATokenizer.from_dict(dict(state))
    except Exception:
        pass
    try:
        from dna_lm.tokenizer import build_tokenizer

        model_cfg = cfg.get("model", {}) if isinstance(cfg, dict) else {}
        return build_tokenizer(model_cfg)
    except Exception:
        pass
    try:
        from dna_lm.tokenizer import DNATokenizer

        return DNATokenizer()  # 固定的默认词表
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 数据加载胶水层（与 dna_lm.fasta / dna_lm.dataset 的集成）
# ---------------------------------------------------------------------------

def _resolve_fasta_files(cfg: TrainingConfig) -> List[str]:
    """解析用于训练/评估的 FASTA 文件列表。

    优先顺序：
      1. ``data.manifest_path``（或 ``data.manifest``）：在 genome manifest 中
         标记为 ``selected`` 的文件（``selection.primary_file`` +
         任何其他 ``files[*].selected``）。
      2. ``data.data_dir``：通过 ``dna_lm.fasta.find_fasta_files``
         在该目录下发现的所有 FASTA。
    """
    from dna_lm.fasta import find_fasta_files

    data = cfg.data or {}
    files: List[str] = []
    manifest_path = data.get("manifest_path") or data.get("manifest")
    if manifest_path:
        p = Path(str(manifest_path))
        if p.exists():
            try:
                manifest = json.loads(p.read_text(encoding="utf-8"))
                primary = (manifest.get("selection") or {}).get("primary_file")
                if primary:
                    files.append(str(primary))
                for f, info in (manifest.get("files") or {}).items():
                    if isinstance(info, dict) and info.get("selected") and str(f) not in files:
                        files.append(str(f))
            except Exception:
                files = []
    if not files:
        data_dir = data.get("data_dir")
        if data_dir:
            files = [str(f) for f in find_fasta_files(data_dir)]
    existing = [f for f in files if Path(f).exists()]
    if existing != files:
        missing = [f for f in files if f not in existing]
        print(f"[warn] 以下 FASTA 文件不存在，已忽略: {missing}")
    return existing


def build_training_loaders(
    cfg: TrainingConfig, tokenizer: Any = None
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """使用同级模块（惰性导入）从配置的 FASTA 数据构建
    ``(train_loader, val_loader, test_loader, plan)``。

    流水线：解析 FASTA 文件（以 manifest 优先）-> 由
    ``artifacts/cache/fasta`` 下持久缓存提供的逐文件记录索引
    （:func:`dna_lm.fasta.load_fasta_records_cached`；只有在缓存缺失或
    失效时才完整扫描数 GB 的组装序列）-> 确定性划分方案
    （:func:`dna_lm.dataset.build_datasets`，其
    :class:`dna_lm.dataset.SplitConfig` 由 ``cfg.data`` 构建）->
    使用 ``dna_lm.dataset.collate_stack`` 的 ``DataLoader``。

    缓存行为由 ``data.cache_dir``（默认为仓库根目录下的
    ``artifacts/cache/fasta``）和 ``data.cache`` 控制（默认 ``True``；
    设为 ``False`` 可强制重新扫描）。

    batch 是形状为 ``[B, context_length]`` 的二元组
    ``(input_ids, labels)``（input = seq[0:C], target = seq[1:C+1]）。

    训练流的确定性（checkpoint 续训安全）：训练 DataLoader **不**做
    shuffle——每个 epoch 的窗口列表在
    :func:`dna_lm.dataset.make_train_windows` 内部作为 ``(seed, epoch)``
    的纯函数被抽取*并*打乱，loader 按列表顺序提供。由此产生的 batch 流
    是 ``(seed, epoch, position)`` 的纯函数，与 ``num_workers`` 无关，
    因此续训的 Trainer（跳到 checkpoint 记录的 ``position_in_epoch``）
    能精确复现未中断的流。Trainer 通过
    ``DNAWindowDataset.set_epoch`` 驱动每个 epoch 的窗口重建。
    验证/测试 loader 与之前一样保持不 shuffle 且确定性。
    """
    from dna_lm.dataset import SplitConfig, build_datasets, collate_stack
    from dna_lm.fasta import fasta_cache_status, load_fasta_records_cached

    data = cfg.data or {}
    files = _resolve_fasta_files(cfg)
    if not files:
        raise RuntimeError(
            "未找到任何 FASTA 文件：请检查配置中的 data.data_dir 或 "
            "data.manifest_path（例如 data_dir: dataset/T2Ths1）。"
        )

    split_cfg = SplitConfig(
        val_contigs=tuple(data.get("val_contigs") or ("chr21",)),
        test_contigs=tuple(data.get("test_contigs") or ("chr22",)),
        exclude_contigs=tuple(data.get("exclude_contigs") or ("chrM",)),
        include_sex_in_train=bool(data.get("include_sex_in_train", True)),
        context_length=int(data.get("context_length") or cfg.context_length),
        max_train_bases=data.get("max_train_bases", 10_000_000),
        max_val_bases=data.get("max_val_bases", 1_000_000),
        max_test_bases=data.get("max_test_bases", 1_000_000),
        seed=cfg.seed,
        chunk_size=int(data.get("chunk_size", 1 << 20)),
        ignore_n_in_loss=bool(data.get("ignore_n_in_loss", False)),
    )
    cache_dir = data.get("cache_dir")
    use_cache = bool(data.get("cache", True))
    file_records: Dict[str, List[Any]] = {}
    for f in files:
        if use_cache:
            st = fasta_cache_status(f, chunk_size=split_cfg.chunk_size, cache_dir=cache_dir)
            state = "hit" if st["hit"] else f"miss ({st['reason']}); scanning"
            print(f"[fasta-cache] {state}: {f}")
        file_records[str(f)] = list(
            load_fasta_records_cached(
                f,
                chunk_size=split_cfg.chunk_size,
                cache_dir=cache_dir,
                use_cache=use_cache,
            )
        )
    result = build_datasets(file_records, split_cfg)
    plan = result["plan"]

    class _OffsetSequentialSampler(torch.utils.data.Sampler):
        """带可变续训偏移量的顺序 sampler。

        在 sampler 层应用偏移量，可避免 DataLoader worker
        仅仅为了丢弃 batch 而读取已消费的窗口。
        """
        def __init__(self, dataset):
            self.dataset = dataset
            self.start = 0

        def set_start(self, start: int) -> None:
            self.start = max(0, min(int(start), len(self.dataset)))

        def __iter__(self):
            return iter(range(self.start, len(self.dataset)))

        def __len__(self):
            return max(0, len(self.dataset) - self.start)

    def _loader(ds, shuffle: bool, batch_size: int, resumable: bool = False):
        sampler = _OffsetSequentialSampler(ds) if resumable else None
        return torch.utils.data.DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle if sampler is None else False,
            sampler=sampler,
            num_workers=cfg.num_workers,
            collate_fn=collate_stack,
        )

    # 训练 loader 刻意不做 shuffle：每个 epoch 的窗口列表
    # 已在 make_train_windows(seed, epoch) 内部打乱，且该流
    # 必须保持为 (seed, epoch, position) 的纯函数，以便 checkpoint
    # 续训能精确复现未中断的 batch 顺序（见函数 docstring
    # 和 DNAWindowDataset.set_epoch）。
    train_loader = _loader(result["train"], shuffle=False, batch_size=cfg.micro_batch_size, resumable=True)
    val_loader = _loader(result["val"], shuffle=False, batch_size=cfg.micro_batch_size)
    test_loader = _loader(result["test"], shuffle=False, batch_size=cfg.micro_batch_size)
    return train_loader, val_loader, test_loader, plan


# ---------------------------------------------------------------------------
# checkpoint 机制
# ---------------------------------------------------------------------------

def _atomic_torch_save(state: Dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _atomic_json_write(data: Dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def save_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        try:
            state["cuda"] = [s for s in torch.cuda.get_rng_state_all()]
        except Exception:
            state["cuda"] = None
    else:
        state["cuda"] = None
    state["random"] = random.getstate()
    try:
        import numpy as np

        state["numpy"] = np.random.get_state()
    except Exception:
        state["numpy"] = None
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if state.get("cuda"):
        try:
            torch.cuda.set_rng_state_all(state["cuda"])
        except Exception:
            pass
    if "random" in state:
        random.setstate(state["random"])
    if state.get("numpy"):
        try:
            import numpy as np

            np.random.set_state(state["numpy"])
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """运行训练循环，包含梯度累积、AMP、裁剪、
    原子 checkpoint（支持续训）以及本地 JSONL/CSV/TensorBoard 日志。

    checkpoint 包含 model、tokenizer、config、manifest（尽力而为）、
    optimizer、scheduler、GradScaler 和 global step，以及 RNG state。

    checkpoint 策略：
    * 每 ``save_interval`` 步（以及最后一步）写入原子
      ``step-{global_step:06d}.pt`` 并刷新 ``latest.pt``；
    * 每当验证 CE 改善时，写入原子 ``best.pt``
      （完全可续训，带 ``best``/``val_ce``/``best_step`` 标记）；
    * step checkpoint 按 ``keep_last_checkpoints`` /
      ``milestone_interval`` 轮换（``latest.pt`` / ``best.pt`` 永不删除）。
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        train_loader,
        val_loader=None,
        *,
        config: TrainingConfig,
        device: Optional[Union[str, torch.device]] = None,
        run_dir: Optional[Union[str, Path]] = None,
        manifest: Optional[Dict[str, Any]] = None,
    ):
        self.config = config
        self.device = resolve_device(config.device if device is None else str(device))
        self.precision = resolve_precision(config.precision, self.device)
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.manifest = manifest
        self.pad_id = tokenizer_pad_id(tokenizer)
        self.unk_id = tokenizer_unk_id(tokenizer)

        self.optimizer = build_optimizer(self.model, config)
        self.scheduler = build_scheduler(self.optimizer, config, config.max_steps)
        self.scaler = None
        if self.precision == "fp16":
            # init_scale 较小，避免小模型在最初若干步因溢出被跳过而浪费；
            # GradScaler 之后仍会逐渐将其增大。
            scaler_kwargs: Dict[str, Any] = {
                "enabled": True, "init_scale": 4096.0, "growth_factor": 2.0,
                "backoff_factor": 0.5, "growth_interval": 2000,
            }
            try:
                self.scaler = _GRAD_SCALER("cuda", **scaler_kwargs)
            except Exception:
                self.scaler = _GRAD_SCALER(**scaler_kwargs)
            if not _grad_scaler_works(self.device):
                print(
                    f"[warn] GradScaler 在 {self.device} 上不可用（unscale 产生 NaN），"
                    "fp16 将使用无 loss-scaling 模式继续。"
                )
                self.scaler = None

        self.global_step = 0
        self.epoch = 0
        self.tokens_seen = 0
        self.best_val_ce = float("inf")
        self.best_step: Optional[int] = None   # 产生 best.pt 的 step
        self.last_grad_norm: Optional[float] = None
        self._first_batch_checked = False
        # 流续训簿记（step 纯函数数据方案）：当前 epoch 已服务了多少个
        # batch，以及 checkpoint 续训后下一次 epoch 迭代开始时要跳过
        # 多少个 batch。使续训运行保持在未中断运行本会产生的精确
        # batch 流上。
        self._position_in_epoch = 0
        self._skip_batches = 0

        if run_dir is None:
            run_name = config.run_name or f"dna_lm_{time.strftime('%Y%m%d_%H%M%S')}"
            run_name = run_name.replace("/", "_").replace("\\", "_")
            run_dir = Path(config.log_dir) / run_name
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logger = RunLogger(self.run_dir, config)
        self.cp_dir = Path(config.checkpoint_dir) / self.run_dir.name

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------
    def _check_train_data(self) -> None:
        try:
            n = len(self.train_loader)
        except TypeError:
            n = None
        if n == 0:
            raise RuntimeError(
                "训练数据为空：train DataLoader 不包含任何样本。"
                "请检查 manifest 路径与 data.max_train_bases 等配置。"
            )

    def _check_first_batch(self, pb: Dict[str, Any]) -> None:
        if self._first_batch_checked:
            return
        self._first_batch_checked = True
        valid = pb["valid_mask"]
        n_valid = int(valid.sum().item())
        if n_valid > 0:
            unk = int((pb["input_ids"][valid] == self.unk_id).sum().item())
            ratio = unk / n_valid
            if ratio > self.config.max_unk_ratio:
                raise RuntimeError(
                    f"异常字符比例过高：有效 token 中 UNK 占比 {ratio:.3%} "
                    f"(> max_unk_ratio={self.config.max_unk_ratio})。"
                    "请检查数据/分词器配置（例如是否应开启 strict 模式）。"
                )
            # 当 ignore_n_in_loss 生效时 target 会被改写为 PAD，因此改为
            # 在（未被掩码的）输入上下文上度量数据的 N 比例。
            n_frac = int((pb["input_ids"][valid] == tokenizer_base_ids(self.tokenizer)["N"]).sum().item())
            if n_frac / n_valid > 0.2:
                print(
                    f"[warn] 训练数据中 N 碱基占比 {n_frac / n_valid:.1%} 偏高，"
                    "请确认该数据符合预期。"
                )

    def _check_disk(self, cp_dir: Path) -> None:
        try:
            free = shutil.disk_usage(str(cp_dir)).free
            min_free = self.config.min_free_disk_gb * (1 << 30)
            if free < min_free:
                raise RuntimeError(
                    f"磁盘空间不足：{cp_dir} 所在磁盘剩余 {free / 1e9:.2f} GB "
                    f"< 配置下限 {self.config.min_free_disk_gb} GB，已中止保存 checkpoint。"
                )
        except OSError:
            pass

    def _scaler_active(self) -> bool:
        if self.scaler is None:
            return False
        try:
            return bool(self.scaler.is_enabled())
        except TypeError:  # 更早的构建将其暴露为属性
            return bool(self.scaler.is_enabled)

    def _prepare_train_epoch(self) -> None:
        """将训练数据集指向当前 epoch 的窗口流。

        在 step 纯函数数据方案下，epoch 的窗口列表是 ``(seed, epoch)``
        的确定性函数（见
        :meth:`dna_lm.dataset.DNAWindowDataset.set_epoch`）；在此重建它
        可使中断的运行保持在未中断运行本会使用的精确流上。
        没有 ``set_epoch`` 的数据集（普通测试替身）保持不动。
        """
        ds = getattr(self.train_loader, "dataset", None)
        set_epoch = getattr(ds, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(self.epoch)
        sampler = getattr(self.train_loader, "sampler", None)
        set_start = getattr(sampler, "set_start", None)
        if callable(set_start):
            batch_size = int(getattr(self.train_loader, "batch_size", 1) or 1)
            set_start(self._position_in_epoch * batch_size)

    # ------------------------------------------------------------------
    # checkpoint
    # ------------------------------------------------------------------
    def checkpoint_state(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "format": "dna_lm_checkpoint",
            "global_step": self.global_step,
            "epoch": self.epoch,
            "position_in_epoch": self._position_in_epoch,
            "tokens_seen": self.tokens_seen,
            "best_val_ce": self.best_val_ce,
            "best_step": self.best_step,
            "precision": self.precision,
            "config": self.config.to_dict(),
            "tokenizer": serialize_tokenizer(self.tokenizer),
            "manifest": self.manifest,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else None,
            "rng_state": save_rng_state(),
            "created_at": time.time(),
        }

    def save_checkpoint(self, tag: Optional[str] = None) -> Path:
        """原子地保存 checkpoint 并刷新 ``latest.pt``。"""
        cp_dir = self.cp_dir
        cp_dir.mkdir(parents=True, exist_ok=True)
        self._check_disk(cp_dir)
        state = self.checkpoint_state()
        step_file = cp_dir / f"step-{self.global_step:06d}.pt"
        _atomic_torch_save(state, step_file)

        # 原子地刷新 latest.pt（复制相同的字节）
        latest = cp_dir / "latest.pt"
        tmp = cp_dir / f".latest.tmp.{os.getpid()}"
        shutil.copyfile(step_file, tmp)
        os.replace(tmp, latest)

        # checkpoint_dir 根目录下的指针文件，用于 --resume 发现
        _atomic_json_write(
            {
                "run_name": self.run_dir.name,
                "checkpoint_dir": str(cp_dir),
                "latest": step_file.name,
                "global_step": self.global_step,
                "updated_at": time.time(),
            },
            Path(self.config.checkpoint_dir) / "latest_run.json",
        )
        self.logger.log(
            {
                "event": "checkpoint_saved",
                "step": self.global_step,
                "tag": tag or "step",
                "path": str(step_file),
            }
        )
        # 每次保存后应用轮换策略（interval / final）。
        # 绝不触碰 latest.pt / best.pt。
        self._rotate_step_checkpoints()
        return step_file

    def save_best_checkpoint(self) -> Path:
        """原子地保存 ``best.pt``（当前验证 CE 最佳的模型）。

        当验证 CE 改善时由 :meth:`_run_eval` 调用。``best.pt``
        是完全可续训的 checkpoint（schema 与 step checkpoint 相同，
        另加 ``best=True`` / ``val_ce`` / ``best_step`` 标记），因此可
        直接用于 ``--resume-from <run>/best.pt`` 或 eval/score/sample CLI。
        """
        cp_dir = self.cp_dir
        cp_dir.mkdir(parents=True, exist_ok=True)
        self._check_disk(cp_dir)
        state = self.checkpoint_state()
        state["best"] = True
        state["val_ce"] = self.best_val_ce
        state["best_step"] = self.best_step
        path = cp_dir / "best.pt"
        _atomic_torch_save(state, path)
        self.logger.log(
            {
                "event": "best_checkpoint_saved",
                "step": self.global_step,
                "val_ce": round(self.best_val_ce, 6),
                "best_step": self.best_step,
                "path": str(path),
            }
        )
        return path

    def _rotate_step_checkpoints(self) -> None:
        """执行可配置的 step checkpoint 轮换策略。

        保留 ``keep_last_checkpoints`` 个最新的 ``step-*.pt`` 文件，外加
        每 ``milestone_interval`` 步一个 milestone checkpoint（正倍数，
        例如 10000 / 20000 / ...）。``latest.pt`` 和 ``best.pt``
        不会匹配 ``step-*.pt``，因此永远不会被删除。设置
        ``keep_last_checkpoints <= 0`` 会保留每个 step checkpoint（关闭
        轮换）。删除是尽力而为的：无法删除的文件会被记录并跳过，
        绝不视为致命错误。
        """
        cfg = self.config
        keep_last = int(cfg.keep_last_checkpoints)
        milestone = int(cfg.milestone_interval)
        if keep_last <= 0:
            return  # 关闭轮换：保留所有 step checkpoint
        entries: List[Tuple[int, Path]] = []
        for p in sorted(self.cp_dir.glob("step-*.pt")):
            try:
                step = int(p.stem.rsplit("-", 1)[-1])
            except (ValueError, IndexError):
                continue  # 不是 step-<N>.pt 文件；保持不动
            entries.append((step, p))
        if not entries:
            return
        entries.sort()
        keep = {step for step, _ in entries[-keep_last:]}
        if milestone > 0:
            keep |= {step for step, _ in entries if step > 0 and step % milestone == 0}
        for step, p in entries:
            if step in keep:
                continue
            try:
                p.unlink()
                self.logger.log(
                    {"event": "checkpoint_rotated", "step": step, "path": str(p)}
                )
            except OSError as e:  # pragma: no cover - 尽力清理
                self.logger.log(
                    {"event": "checkpoint_rotate_failed", "step": step,
                     "path": str(p), "error": f"{type(e).__name__}: {e}"}
                )

    def find_latest_checkpoint(self) -> Path:
        if (self.cp_dir / "latest.pt").exists():
            return self.cp_dir / "latest.pt"
        pointer = Path(self.config.checkpoint_dir) / "latest_run.json"
        if pointer.exists():
            try:
                info = json.loads(pointer.read_text(encoding="utf-8"))
                p = Path(info["checkpoint_dir"]) / info["latest"]
                if p.exists():
                    return p
            except Exception:
                pass
        matches = sorted(self.cp_dir.glob("step-*.pt"))
        if not matches:
            raise FileNotFoundError(
                f"未找到可恢复的 checkpoint：目录 {self.cp_dir} 下没有 step-*.pt 或 latest.pt"
            )
        return matches[-1]

    def load_checkpoint(
        self, path: Optional[Union[str, Path]] = None, load_optimizer: bool = True
    ) -> Tuple[Dict[str, Any], Path]:
        """从 ``path`` 续训（或自动发现最新的 checkpoint）。恢复 model、
        optimizer、scheduler、scaler、global step、epoch 内流位置
        和 RNG state。对于 epoch 中段的 checkpoint，trainer 会跳过当前
        epoch 已消费的 batch（见 :meth:`train`），因此续训后的 batch 流
        与未中断的运行相同。"""
        if path is None:
            path = self.find_latest_checkpoint()
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"checkpoint 不存在: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("format") != "dna_lm_checkpoint":
            raise ValueError(f"{path} 不是 dna_lm checkpoint 文件")

        self.model.load_state_dict(ckpt["model_state_dict"])
        if load_optimizer:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if self.scaler is not None and ckpt.get("scaler_state_dict") is not None:
                self.scaler.load_state_dict(ckpt["scaler_state_dict"])
            # LambdaLR 会从 checkpoint 恢复 base_lrs / param-group lr，
            # 当两次运行之间配置的 learning_rate 发生变化时，这会悄悄沿用
            # *旧* 的调度。重新应用新的 base LR，使以不同 LR 续训真正生效。
            ckpt_cfg = ckpt.get("config") or {}
            ckpt_lr = ckpt_cfg.get("learning_rate") if isinstance(ckpt_cfg, dict) else None
            if ckpt_lr is not None and float(ckpt_lr) != float(self.config.learning_rate):
                new_lr = float(self.config.learning_rate)
                for g in self.optimizer.param_groups:
                    g["lr"] = new_lr
                    g["initial_lr"] = new_lr
                try:
                    self.scheduler.base_lrs = [new_lr] * len(self.optimizer.param_groups)
                    self.scheduler._last_lr = [new_lr] * len(self.optimizer.param_groups)
                except Exception:  # noqa: BLE001 - 尽力重置 scheduler
                    pass
                print(
                    f"[resume] learning_rate 变更 {float(ckpt_lr):.2e} -> "
                    f"{new_lr:.2e}；scheduler 基线已重置（后续按新配置衰减）"
                )
        self.global_step = int(ckpt.get("global_step", 0))
        self.epoch = int(ckpt.get("epoch", 0))
        position = int(ckpt.get("position_in_epoch", 0))
        self._position_in_epoch = position
        try:
            batches_per_epoch = len(self.train_loader)
        except TypeError:
            batches_per_epoch = 0
        # position == L（整个 epoch 已消费）在下一个 epoch 边界续训，
        # 不跳过；position < L 在 epoch 中段的 position 处续训。
        self._skip_batches = (
            (position % batches_per_epoch) if batches_per_epoch else 0
        )
        self.tokens_seen = int(ckpt.get("tokens_seen", 0))
        self.best_val_ce = float(ckpt.get("best_val_ce", float("inf")))
        self.best_step = (
            int(ckpt["best_step"]) if ckpt.get("best_step") is not None else None
        )
        restore_rng_state(ckpt.get("rng_state"))
        if ckpt.get("manifest") is not None and self.manifest is None:
            self.manifest = ckpt.get("manifest")
        return ckpt, path

    # ------------------------------------------------------------------
    # 训练 step
    # ------------------------------------------------------------------
    def forward_backward(self, batch: Any, micro_index: int) -> Tuple[float, int]:
        pb = prepare_batch(batch, self.device, self.pad_id)
        if not self._first_batch_checked:
            self._check_first_batch(pb)
        with autocast_ctx(self.device, self.precision):
            outputs = _forward_model(self.model, pb["input_ids"], pb["attention_mask"])
        logits = extract_logits(outputs)
        loss = compute_loss(logits, pb["labels"], pb["ignore_index"])
        loss_val = float(loss.detach())
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"训练 loss 非有限 (NaN/Inf): {loss_val} @ global_step={self.global_step} "
                f"micro={micro_index}。请检查学习率 / 数据 / 精度设置。"
            )
        scaled = loss / self.config.gradient_accumulation_steps
        if self._scaler_active():
            self.scaler.scale(scaled).backward()
        else:
            scaled.backward()
        return loss_val, pb["n_tokens"]

    def optimizer_step(self) -> None:
        """裁剪并执行一次优化器 step。

        启用 GradScaler 时，发生溢出的窗口（梯度非有限）*并非*致命：
        ``scaler.step`` 会跳过更新，``scaler.update`` 将 scale 减半，
        这是 fp16 设计好的恢复路径。
        """
        scaler_active = self._scaler_active()
        if scaler_active:
            self.scaler.unscale_(self.optimizer)
        grad_norm = nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.gradient_clip_norm
        )
        finite = bool(torch.isfinite(grad_norm).item())
        if not finite and not scaler_active:
            raise RuntimeError(
                f"梯度范数非有限 (NaN/Inf): {float(grad_norm)} @ global_step={self.global_step}"
            )
        if scaler_active:
            self.scaler.step(self.optimizer)  # 若梯度溢出则跳过该 step
            self.scaler.update()
        else:
            self.optimizer.step()
        self.scheduler.step()
        self.last_grad_norm = float(grad_norm)
        self.global_step += 1

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def train(self) -> Dict[str, Any]:
        cfg = self.config
        total_p, trainable_p = count_parameters(self.model)
        self.logger.log(
            {
                "event": "train_start",
                "device": str(self.device),
                "precision": self.precision,
                "num_parameters": total_p,
                "trainable_parameters": trainable_p,
                "micro_batch_size": cfg.micro_batch_size,
                "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
                "effective_batch_size": cfg.effective_batch_size,
                "context_length": cfg.context_length,
                "tokens_per_step_estimate": cfg.effective_batch_size * cfg.context_length,
                "max_steps": cfg.max_steps,
                "max_epochs": cfg.max_epochs,
                "warmup_steps": warmup_steps_of(cfg),
                "scheduler": cfg.scheduler,
                "learning_rate": cfg.learning_rate,
                "optimizer": cfg.optimizer,
                "gradient_clip_norm": cfg.gradient_clip_norm,
            }
        )
        self._check_train_data()

        wall_t0 = time.time()
        try:
            while self.global_step < cfg.max_steps:
                # 续训簿记：从 checkpoint 恢复后，跳过中断前已消费的
                # batch，并且（仅在此之后）推进 epoch 计数器，使 batch
                # 流从中断运行停止的精确位置继续，而不是从 epoch 开头
                # 重新开始。
                skip_now = self._skip_batches
                self._skip_batches = 0
                if skip_now == 0:
                    self.epoch += 1
                    self._position_in_epoch = 0
                self._prepare_train_epoch()
                sampler = getattr(self.train_loader, "sampler", None)
                sampler_has_offset = callable(getattr(sampler, "set_start", None))
                skip_in_iterator = 0 if sampler_has_offset else skip_now
                self.logger.log(
                    {
                        "event": "epoch_start",
                        "epoch": self.epoch,
                        "position_in_epoch": self._position_in_epoch,
                        "skip_batches": skip_now,
                    }
                )
                self.optimizer.zero_grad(set_to_none=True)
                micro_in_window = 0
                window_tokens = 0
                window_loss_sum = 0.0
                window_t0 = time.time()
                for batch in self.train_loader:
                    if self.global_step >= cfg.max_steps:
                        break
                    if skip_in_iterator > 0:
                        skip_in_iterator -= 1
                        continue
                    self._position_in_epoch += 1
                    loss_val, ntok = self.forward_backward(batch, micro_in_window)
                    window_tokens += ntok
                    window_loss_sum += loss_val
                    micro_in_window += 1
                    if micro_in_window >= cfg.gradient_accumulation_steps:
                        self._finalize_window(
                            window_tokens,
                            time.time() - window_t0,
                            window_loss_sum / micro_in_window,
                        )
                        self.optimizer.zero_grad(set_to_none=True)
                        micro_in_window = 0
                        window_tokens = 0
                        window_loss_sum = 0.0
                        window_t0 = time.time()
                        if self.global_step >= cfg.max_steps:
                            break
                # 冲刷不完整的累积窗口（loader 在窗口中途耗尽）
                if micro_in_window > 0 and self.global_step < cfg.max_steps:
                    self._finalize_window(
                        window_tokens,
                        time.time() - window_t0,
                        window_loss_sum / micro_in_window,
                    )
                    self.optimizer.zero_grad(set_to_none=True)
                if cfg.max_epochs and self.epoch >= cfg.max_epochs:
                    self.logger.log(
                        {"event": "train_stop", "reason": f"max_epochs={cfg.max_epochs} reached",
                         "step": self.global_step}
                    )
                    break
        except KeyboardInterrupt:
            self.logger.log(
                {"event": "interrupt", "step": self.global_step,
                 "note": "KeyboardInterrupt; saving final checkpoint"}
            )
        except BaseException as e:  # noqa: BLE001 - 记录后重新抛出
            try:
                self.logger.log({"event": "train_error", "step": self.global_step,
                                 "error": f"{type(e).__name__}: {e}"})
            except Exception:
                pass
            raise

        # 在 logger 仍打开时记录运行结束摘要，然后保存最终 checkpoint
        # 并关闭。
        elapsed = time.time() - wall_t0
        self.logger.log(
            {
                "event": "train_end",
                "step": self.global_step,
                "epoch": self.epoch,
                "tokens_seen": self.tokens_seen,
                "elapsed_s": round(elapsed, 2),
                "final_checkpoint": str(self.cp_dir / f"step-{self.global_step:06d}.pt"),
            }
        )
        try:
            self.save_checkpoint(tag="final")
        except Exception as e:  # noqa: BLE001
            try:
                self.logger.log({"event": "checkpoint_error", "error": f"{type(e).__name__}: {e}"})
            except Exception:
                pass
            raise
        self.logger.close()

        return {
            "global_step": self.global_step,
            "epoch": self.epoch,
            "tokens_seen": self.tokens_seen,
            "elapsed_s": elapsed,
            "best_val_ce": self.best_val_ce,
            "final_checkpoint": str(self.cp_dir / f"step-{self.global_step:06d}.pt"),
        }

    def _finalize_window(self, window_tokens: int, window_elapsed: float, window_loss_mean: Optional[float]) -> None:
        cfg = self.config
        self.tokens_seen += window_tokens
        self.optimizer_step()
        step = self.global_step
        tps = window_tokens / max(window_elapsed, 1e-9)
        gpu_mem = 0.0
        if self.device.type == "cuda" and torch.cuda.is_available():
            gpu_mem = float(torch.cuda.memory_allocated(self.device)) / (1024 ** 2)
        lr = self.optimizer.param_groups[0]["lr"]

        record: Dict[str, Any] = {
            "event": "train",
            "step": step,
            "epoch": self.epoch,
            "train_loss": round(window_loss_mean, 6) if window_loss_mean is not None else None,
            "grad_norm": round(self.last_grad_norm, 4) if self.last_grad_norm is not None else None,
            "lr": float(lr),
            "tokens_in_step": int(window_tokens),
            "tokens_per_second": round(tps, 2),
            "total_tokens": self.tokens_seen,
            "gpu_mem_mib": round(gpu_mem, 1),
        }
        scalars = {
            "train/loss": record["train_loss"],
            "train/grad_norm": record["grad_norm"],
            "train/lr": record["lr"],
            "train/tokens_per_second": record["tokens_per_second"],
            "train/gpu_mem_mib": record["gpu_mem_mib"],
        }
        should_log = (step % cfg.log_interval == 0) or step <= 1
        if should_log:
            self.logger.log(record)
            self.logger.log_scalars(scalars, step)

        if cfg.eval_interval > 0 and step % cfg.eval_interval == 0:
            self._run_eval(step)

        if cfg.save_interval > 0 and step % cfg.save_interval == 0:
            self.save_checkpoint(tag="interval")

    def _run_eval(self, step: int) -> None:
        if self.val_loader is None:
            self.logger.log({"event": "eval", "step": step, "note": "no validation loader"})
            return
        try:
            n = len(self.val_loader)
        except TypeError:
            n = None
        if n == 0:
            self.logger.log(
                {"event": "eval", "step": step, "note": "validation split is empty; skipping"}
            )
            return
        metrics = evaluate(
            self.model,
            self.val_loader,
            self.tokenizer,
            device=self.device,
            precision=self.config.eval_precision,
            max_batches=self.config.eval_batches,
            split="val",
        )
        if metrics.get("mean_ce") is not None:
            ce = float(metrics["mean_ce"])
            if ce < self.best_val_ce:
                self.best_val_ce = ce
                self.best_step = step
                self.save_best_checkpoint()
        record = {
            "event": "eval",
            "step": step,
            "val_loss": metrics.get("mean_ce"),
            "val_ppl": metrics.get("perplexity"),
            "val_acc": metrics.get("accuracy"),
            "val_base_accuracy": metrics.get("base_accuracy"),
            "val_base_loss": metrics.get("base_loss"),
            "val_n_tokens": metrics.get("n_tokens"),
            "val_tokens_per_second": metrics.get("tokens_per_second"),
            "best_val_ce": round(self.best_val_ce, 6),
        }
        self.logger.log(record)
        self.logger.log_scalars(
            {
                "eval/loss": metrics.get("mean_ce"),
                "eval/perplexity": metrics.get("perplexity"),
                "eval/accuracy": metrics.get("accuracy"),
                "eval/best_val_ce": self.best_val_ce,
            },
            step,
        )
        if metrics.get("base_accuracy"):
            for base, acc in metrics["base_accuracy"].items():
                if acc is not None:
                    self.logger.log_scalars({f"eval/acc_{base}": acc}, step)

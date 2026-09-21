"""用于 DNA 的原生 PyTorch decoder-only 因果 Transformer 语言模型。

本模块实现一个小型 GPT 风格的因果语言模型，包含：

* 单碱基 token 词表（默认 ``[PAD] [BOS] [EOS] [UNK] A C G T N``，
  即 ``vocab_size = 9``），
* 在每个注意力层内应用 RoPE（rotary position embedding），
* 严格的因果注意力掩码（未来 token 永远不影响更早的位置——已由单元测试验证），
* next-base 预测损失：对齐的交叉熵 ``CE(logits[t], target[t])``，
  目标右移 ``target = sequence[1:L+1]``（数据集约定），并忽略
  ``[PAD]`` 位置（``ignore_index = config.pad_token_id``），
* 可选的输入/输出 embedding 权重共享
  （默认 ``tie_input_output_embeddings=True``），
* 完全可序列化的 :class:`DNAConfig`（JSON），以及
  ``save_pretrained`` / ``from_pretrained`` checkpoint 辅助方法，
* 不依赖 Hugging Face 或任何外部模型代码——模型从随机初始化开始训练。

可移植性
-----------
本模块从不直接调用 ``torch.cuda.*``。设备始终取自模型参数
（``next(model.parameters()).device``）或显式传入，因此同一份代码
既能在 CPU 上运行，也能在暴露标准 ``torch.cuda`` API 的海光 (Hygon) DCU
加速器上运行。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DNAConfig", "CausalLMOutput", "CausalDNAModel"]


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


@dataclass
class DNAConfig:
    """:class:`CausalDNAModel` 的可序列化配置。

    字段名遵循项目规范中的 ``configs/dna_lm_small.yaml``。
    加载的 JSON/YAML dict 中出现的额外键会被忽略（未知键
    不会导致反序列化崩溃），从而使配置对仅训练用的设置
    保持前向兼容。
    """

    model_type: str = "causal_transformer"
    vocab_size: int = 9
    num_layers: int = 6
    hidden_size: int = 384
    num_attention_heads: int = 6
    intermediate_size: int = 1536
    context_length: int = 512
    dropout: float = 0.1
    tie_input_output_embeddings: bool = True
    position_encoding: str = "rope"
    # 注意力实现："auto"（安全默认值，在当前设备上选择更快/正确的
    # 后端）、"eager"（手动 qk^T + softmax + attn@v），
    # 或 "sdpa"（torch.nn.functional.scaled_dot_product_attention，
    # 配合 is_causal=True）。三者在数值上一致；参见
    # tests/test_model.py::test_attention_backend_*。
    attention_backend: str = "auto"
    # --- 额外字段（安全默认值，不属于规范 YAML）---
    pad_token_id: int = 0  # [PAD] 是词表的第一个 token
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if self.model_type != "causal_transformer":
            raise ValueError(
                f"Unsupported model_type {self.model_type!r}; "
                "only 'causal_transformer' is implemented."
            )
        if self.position_encoding != "rope":
            raise ValueError(
                f"Unsupported position_encoding {self.position_encoding!r}; "
                "only 'rope' is implemented."
            )
        if self.attention_backend not in ("auto", "eager", "sdpa"):
            raise ValueError(
                f"Unsupported attention_backend {self.attention_backend!r}; "
                "choose 'auto', 'eager' or 'sdpa'."
            )
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.num_attention_heads < 1:
            raise ValueError(
                f"num_attention_heads must be >= 1, got {self.num_attention_heads}"
            )
        if self.context_length < 1:
            raise ValueError(
                f"context_length must be >= 1, got {self.context_length}"
            )
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        head_dim = self.hidden_size // self.num_attention_heads
        if head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires an even head dimension, got head_dim={head_dim}; "
                "adjust hidden_size / num_attention_heads."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    # -- 序列化 ------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """以纯 JSON 可序列化 dict 的形式返回配置。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], **overrides: Any) -> "DNAConfig":
        """从 dict 构建配置，忽略未知键。"""
        if not isinstance(data, dict):
            raise TypeError(f"Expected a dict, got {type(data).__name__}")
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        filtered.update(overrides)
        return cls(**filtered)

    def to_json(self) -> str:
        """序列化为 JSON 字符串。"""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text_or_path: Union[str, os.PathLike]) -> "DNAConfig":
        """从 JSON 字符串加载；若该字符串是已存在的文件路径，则从文件加载。"""
        text = str(text_or_path)
        try:
            p = Path(text)
            if p.exists():
                text = p.read_text(encoding="utf-8")
        except OSError:
            # 路径探测失败（例如该字符串是一大段 JSON）；
            # 此时将输入视为原始 JSON 文本。
            text = str(text_or_path)
        return cls.from_dict(json.loads(text))

    def save(self, path: Union[str, os.PathLike]) -> Path:
        """将 ``config.json`` 写入 *path*（自动创建父目录）。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Union[str, os.PathLike]) -> "DNAConfig":
        """读取 ``config.json`` 文件。"""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 模型输出
# ---------------------------------------------------------------------------


@dataclass
class CausalLMOutput:
    """:meth:`CausalDNAModel.forward` 的输出。"""

    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------


class RotaryPositionEmbedding(nn.Module):
    """RoPE cos/sin 缓存以及 rotate-half（GPT-NeoX 风格）的应用。

    位置在每个输入窗口内从 0 开始计数。对于滑动窗口
    打分，每个窗口都从位置 0 重新开始，这是标准的
    滑动窗口约定。
    """

    def __init__(self, head_dim: int, max_positions: int, base: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.max_positions = max_positions
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )  # (head_dim // 2,)
        t = torch.arange(max_positions, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (max_positions, head_dim // 2)
        self.register_buffer("cos_cached", torch.cos(freqs), persistent=False)
        self.register_buffer("sin_cached", torch.sin(freqs), persistent=False)

    def apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """对形状为 ``(B, H, L, D)`` 的 queries/keys 应用 RoPE。"""
        L = q.size(2)
        if positions is None:
            positions = torch.arange(L, device=q.device, dtype=torch.long)
        cos = self.cos_cached[positions].to(device=q.device, dtype=q.dtype)
        sin = self.sin_cached[positions].to(device=q.device, dtype=q.dtype)
        h = self.head_dim // 2
        cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, L, D//2)
        sin = sin.unsqueeze(0).unsqueeze(0)
        q1, q2 = q[..., :h], q[..., h:]
        k1, k2 = k[..., :h], k[..., h:]
        q_out = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1)
        k_out = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1)
        return q_out, k_out


# ---------------------------------------------------------------------------
# 注意力 / MLP / Transformer block
# ---------------------------------------------------------------------------

# 进程级探测缓存：device.type -> F.scaled_dot_product_attention(..., is_causal=True)
# 在该设备上是否可用。首次使用时按设备类型探测一次（fp32 输入）。
# 在 Hygon K100_AI / ROCm 2.5.1 构建上，fp32 调用使用 math 回退路径，
# 而 bf16/fp16 输入会分派到融合的 flash kernel；二者与手动路径在数值上一致
# （已由单元测试验证）。
_SDPA_PROBE_CACHE: Dict[str, bool] = {}


def _sdpa_works_on(device: torch.device) -> bool:
    """返回 SDPA (is_causal) 是否能在 *device* 上无错误运行。"""
    key = device.type
    if key not in _SDPA_PROBE_CACHE:
        try:
            q = torch.zeros(1, 1, 4, 8, device=device)
            F.scaled_dot_product_attention(q, q, q, is_causal=True)
            _SDPA_PROBE_CACHE[key] = True
        except Exception:
            _SDPA_PROBE_CACHE[key] = False
    return _SDPA_PROBE_CACHE[key]


class CausalSelfAttention(nn.Module):
    def __init__(self, config: DNAConfig):
        super().__init__()
        self.config = config
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.rope = RotaryPositionEmbedding(
            head_dim=self.head_dim, max_positions=config.context_length
        )
        self._use_sdpa: Optional[bool] = None  # 在首次 forward 时惰性解析

    # -- 后端解析 -------------------------------------------------

    def _resolve_backend(self, device: torch.device) -> bool:
        """返回该层是否应在 *device* 上使用 SDPA。"""
        backend = self.config.attention_backend
        if backend == "eager":
            return False
        if backend == "sdpa":
            if not _sdpa_works_on(device):
                raise RuntimeError(
                    "attention_backend='sdpa' requested but "
                    "torch.nn.functional.scaled_dot_product_attention failed "
                    f"on device {device!r} (no available kernel)."
                )
            return True
        # "auto"：SDPA 与手动路径在数值上一致，且在加速器设备（CUDA/DCU/HIP）
        # 上其融合 kernel 至少同样快；而在 CPU 上，模型规模下手动双 GEMM
        # 路径更快，因此 auto 在 CPU 上保持 eager。
        if device.type == "cpu":
            return False
        return _sdpa_works_on(device)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = self.rope.apply_rope(q, k)  # (B, H, L, D)
        if self._use_sdpa is None:
            self._use_sdpa = self._resolve_backend(x.device)
        if self._use_sdpa:
            # is_causal=True 等价于 eager 路径使用的加性 -inf 上三角掩码
            # （精确相等，已在单元测试中验证）；dropout_p 在 softmax 之后
            # 对注意力权重施加 dropout，与 eager 的 attn_dropout 路径完全一致。
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                is_causal=True,
                dropout_p=self.config.dropout if self.training else 0.0,
            )
        else:
            att = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            att = att + causal_mask.to(att.dtype)  # 加性，在 B/H 上广播
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            out = torch.matmul(att, v)  # (B, H, L, D)
        out = out.transpose(1, 2).contiguous().view(B, L, self.config.hidden_size)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, config: DNAConfig):
        super().__init__()
        self.fc_in = nn.Linear(config.hidden_size, config.intermediate_size)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_out(self.act(self.fc_in(x)))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block（GPT-2 风格残差结构）。"""

    def __init__(self, config: DNAConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = MLP(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.ln_1(x), causal_mask))
        x = x + self.dropout(self.mlp(self.ln_2(x)))
        return x


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------


class CausalDNAModel(nn.Module):
    """用于单碱基 DNA 的 decoder-only 因果 Transformer LM。

    Args:
        config: :class:`DNAConfig` 实例。

    Usage::

        config = DNAConfig(vocab_size=9, num_layers=2, hidden_size=128,
                           num_attention_heads=4, intermediate_size=512,
                           context_length=128)
        model = CausalDNAModel(config)
        logits = model(torch.tensor([[4, 5, 6, 7]])).logits      # (1, 4, 9)
        loss = model(input_ids, labels=targets).loss            # 忽略 PAD
    """

    def __init__(self, config: DNAConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.ln_f = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_input_output_embeddings:
            # 共享输入 embedding 与输出投影的权重。
            self.lm_head.weight = self.token_embedding.weight
        self._mask_cache: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}
        self.apply(self._init_weights)

    # -- 初始化 -----------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    # -- 辅助方法 ------------------------------------------------------------

    def num_parameters(self, exclude_embeddings: bool = False) -> int:
        """可训练参数数量（共享权重只计一次）。"""
        seen = set()
        total = 0
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in seen:
                continue  # 跳过共享权重的重复项
            seen.add(id(param))
            if exclude_embeddings and name.startswith("token_embedding"):
                continue
            total += param.numel()
        return total

    def _get_causal_mask(
        self, length: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """加性因果掩码 ``(length, length)``：对角线以上为 -inf。"""
        key = (length, str(device), dtype)
        mask = self._mask_cache.get(key)
        if mask is None or mask.device != device or mask.dtype != dtype:
            mask = torch.triu(
                torch.full((length, length), float("-inf"), dtype=dtype, device=device),
                diagonal=1,
            )
            self._mask_cache[key] = mask
        return mask

    # -- 前向 ------------------------------------------------------------

    def forward(
        self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None
    ) -> CausalLMOutput:
        """运行模型。

        Args:
            input_ids: ``(B, L)`` token id。
            labels: 可选的 ``(B, L)`` *右移目标*（target =
                ``sequence[1:L+1]``），与数据集约定一致。若提供，
                返回的 ``loss`` 为对齐的 next-base 交叉熵
                ``CE(logits[t], labels[t])``，并忽略
                ``config.pad_token_id`` 对应的位置。

        Returns:
            :class:`CausalLMOutput`，包含 ``logits`` ``(B, L, V)`` 及可选的
            ``loss``。
        """
        if input_ids.dim() != 2:
            raise ValueError(
                f"input_ids must be 2-D (batch, seq), got shape {tuple(input_ids.shape)}"
            )
        B, L = input_ids.shape
        if L < 1:
            raise ValueError("input_ids must contain at least one token")
        if L > self.config.context_length:
            raise ValueError(
                f"Sequence length {L} exceeds context_length "
                f"{self.config.context_length}; truncate or increase the config."
            )
        if labels is not None and tuple(labels.shape) != (B, L):
            raise ValueError(
                f"labels shape {tuple(labels.shape)} must match input_ids "
                f"{(B, L)}"
            )
        h = self.token_embedding(input_ids)
        h = self.drop(h)
        causal_mask = self._get_causal_mask(L, h.device, h.dtype)
        for block in self.blocks:
            h = block(h, causal_mask)
        h = self.ln_f(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = self.compute_loss(logits, labels)
        return CausalLMOutput(logits=logits, loss=loss)

    def get_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """只返回 ``logits`` 的便捷封装。"""
        return self.forward(input_ids).logits

    def compute_loss(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """对齐的 next-base 交叉熵，忽略 ``[PAD]``。

        约定（与项目数据集规范及 trainer 的 ``compute_loss`` 一致）：
        ``labels`` 是 *右移目标*，即 ``labels[b, t]`` 是
        ``input_ids[b, t]`` 之后的下一个碱基，
        ``logits[b, t]`` 直接预测 ``labels[b, t]``::

            input  = sequence[0 : L]      target = sequence[1 : L+1]
            loss   = mean_t CE(logits[:, t], target[:, t])

        目标为 ``config.pad_token_id`` 的位置不参与计算。
        若所有目标都是 PAD（退化情况），损失为 0。

        这里刻意不做内部移位：持有数据集 ``(input, right-shifted target)``
        对的调用方可直接把 target 传入 ``forward(input_ids, labels=target)``，
        得到与对齐的 ``F.cross_entropy(logits, target)`` 完全相同的结果。
        """
        if logits.dim() != 3:
            raise ValueError(f"logits must be (B, L, V), got {tuple(logits.shape)}")
        if labels.dim() != 2 or tuple(labels.shape) != logits.shape[:2]:
            raise ValueError(
                f"labels must be (B, L) = {tuple(logits.shape[:2])}, "
                f"got {tuple(labels.shape)}"
            )
        V = logits.size(-1)
        flat_logits = logits.reshape(-1, V)
        flat_labels = labels.reshape(-1)
        if flat_labels.numel() == 0:
            return logits.new_zeros(())
        valid = flat_labels != self.config.pad_token_id
        if not valid.any():
            return logits.new_zeros(())
        return F.cross_entropy(
            flat_logits, flat_labels, ignore_index=self.config.pad_token_id,
            reduction="mean",
        )

    # -- checkpoint 辅助方法 ---------------------------------------------------

    def save_pretrained(self, path: Union[str, os.PathLike]) -> Path:
        """将 ``config.json`` + ``pytorch_model.bin`` 保存到目录。"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.config.save(path / "config.json")
        torch.save(self.state_dict(), path / "pytorch_model.bin")
        return path

    @classmethod
    def from_pretrained(
        cls,
        path: Union[str, os.PathLike],
        map_location: Optional[Union[str, torch.device]] = None,
        strict: bool = True,
    ) -> "CausalDNAModel":
        """加载用 :meth:`save_pretrained` 保存的模型。"""
        path = Path(path)
        config = DNAConfig.load(path / "config.json")
        model = cls(config)
        state = torch.load(
            path / "pytorch_model.bin",
            map_location=map_location if map_location is not None else "cpu",
            weights_only=False,
        )
        model.load_state_dict(state, strict=strict)
        # 将新建的模型移到请求的设备上（普通的 load_state_dict 只复制数值，
        # 不会改变参数所在设备）。
        if isinstance(map_location, (str, torch.device)):
            model = model.to(map_location)
        return model

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(num_parameters="
            f"{self.num_parameters()}, config={self.config.to_dict()})"
        )

"""独立的 decoder-only 因果 DNA 语言模型。

该模型是一个小型 pre-norm Transformer，带 rotary position embeddings，
词表含 9 个符号（[PAD]、[BOS]、[EOS]、[UNK]、A、C、G、T、N），
目标为 next-base 预测。它专为 MVP 从零编写，不使用也不依赖任何
遗留的 tokenizer、checkpoint 或 codebook 实现。

配套的 DNALMScorer 提供流式 probabilities 方法，返回
range codec 所需的四个 A/C/G/T next-base 概率。它维护 KV cache，
因此不断增长的 DNA 前缀每新增一个碱基只需一次前向。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F

BASES = "ACGT"
PAD, BOS, EOS, UNK = 0, 1, 2, 3
BASE_TO_ID = {b: 4 + i for i, b in enumerate(BASES)}
ID_TO_BASE = {4 + i: b for i, b in enumerate(BASES)}
VOCAB_SIZE = 9


def encode_bases(sequence: str) -> List[int]:
    """将 A/C/G/T 字符串映射为词表 id（遇到其他符号会报错）。"""
    text = sequence.upper()
    out: List[int] = []
    for ch in text:
        if ch not in BASE_TO_ID:
            raise ValueError("unsupported DNA symbol: " + repr(ch))
        out.append(BASE_TO_ID[ch])
    return out


def decode_ids(ids) -> str:
    chars = []
    for token in ids:
        token = int(token)
        if token in ID_TO_BASE:
            chars.append(ID_TO_BASE[token])
        elif token == PAD:
            chars.append("")
        elif token == BOS:
            chars.append("<bos>")
        elif token == EOS:
            chars.append("<eos>")
        elif token == UNK:
            chars.append("N")
        else:
            raise ValueError("unknown token id: " + str(token))
    return "".join(chars)


@dataclass(frozen=True)
class DNA_LMConfig:
    model_type: str = "decoder_only_causal_transformer"
    vocab_size: int = VOCAB_SIZE
    num_layers: int = 6
    hidden_size: int = 384
    num_attention_heads: int = 6
    intermediate_size: int = 1536
    context_length: int = 2048
    position_encoding: str = "rope"
    dropout: float = 0.1
    objective: str = "next_base_prediction"
    version: str = "dna_mvp_lm_v1"

    def __post_init__(self) -> None:
        if self.vocab_size != VOCAB_SIZE:
            raise ValueError("DNA LM vocabulary must contain 9 symbols")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_layers < 1 or self.context_length < 2:
            raise ValueError("invalid transformer dimensions")
        if self.position_encoding != "rope":
            raise ValueError("only rope position encoding is supported")
        if self.objective != "next_base_prediction":
            raise ValueError("only next_base_prediction is supported")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


def _rope_cache(head_dim: int, length: int, device, base: float = 10000.0) -> Tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(length, device=device).float()
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class CausalSelfAttention(nn.Module):
    def __init__(self, config: DNA_LMConfig) -> None:
        super().__init__()
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=False)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.dropout = config.dropout

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache=None):
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if cache is not None:
            past_k, past_v = cache
            if past_k is not None and past_k.shape[2]:
                k = torch.cat([past_k, k], dim=2)
                v = torch.cat([past_v, v], dim=2)
        new_cache = (k, v)
        if length > 1:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(batch, length, width)
        return self.proj(attn), new_cache


class MLP(nn.Module):
    def __init__(self, config: DNA_LMConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, config: DNA_LMConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size)
        self.attn = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.hidden_size)
        self.mlp = MLP(config)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache=None):
        attn_out, new_cache = self.attn(self.norm1(x), cos, sin, cache)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class DNA_LM(nn.Module):
    """带 RoPE 的小型因果 next-base Transformer。"""

    def __init__(self, config: Optional[DNA_LMConfig] = None) -> None:
        super().__init__()
        self.config = config or DNA_LMConfig()
        c = self.config
        self.token_embedding = nn.Embedding(c.vocab_size, c.hidden_size)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.num_layers))
        self.final_norm = nn.LayerNorm(c.hidden_size)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self._rope = {}
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _rope_slice(self, total: int, start: int, length: int, device):
        key = str(device)
        cached = self._rope.get(key)
        if cached is None or cached[0].shape[0] < total:
            size = max(total, self.config.context_length)
            cached = _rope_cache(self.config.head_dim, size, device)
            self._rope[key] = cached
        cos, sin = cached
        cos = cos[start:start + length].unsqueeze(0).unsqueeze(0)
        sin = sin[start:start + length].unsqueeze(0).unsqueeze(0)
        return cos, sin

    def forward(self, input_ids: Tensor, cache=None, use_cache: bool = False):
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be (batch, length)")
        length = int(input_ids.shape[1])
        if cache is None:
            start = 0
        else:
            start = int(cache[0][0].shape[2]) if cache and cache[0][0] is not None else 0
        device = self.token_embedding.weight.device
        cos, sin = self._rope_slice(start + length, start, length, device)
        x = self.token_embedding(input_ids.to(device))
        x = F.dropout(x, p=self.config.dropout, training=self.training)
        new_cache = [] if use_cache else None
        for layer, block in enumerate(self.blocks):
            layer_cache = cache[layer] if cache is not None else None
            x, layer_new = block(x, cos, sin, layer_cache)
            if use_cache:
                new_cache.append(layer_new)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        return (logits, new_cache) if use_cache else logits

    @torch.no_grad()
    def next_base_logits(self, input_ids: Tensor) -> Tensor:
        return self.forward(input_ids)[0, -1]

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def config_dict(self) -> Dict[str, Any]:
        return asdict(self.config)

    def save_checkpoint(self, path: Union[str, Path], **metadata: Any) -> Dict[str, Any]:
        payload = {"format": "dna_mvp_lm_checkpoint", "version": self.config.version,
                   "config": self.config_dict(),
                   "vocab": {"tokens": ["[PAD]", "[BOS]", "[EOS]", "[UNK]", "A", "C", "G", "T", "N"],
                             "base_to_id": BASE_TO_ID},
                   "state_dict": self.state_dict()}
        payload.update(metadata)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, str(target))
        return {k: payload[k] for k in ("format", "version", "config", "vocab") if k in payload}

    @classmethod
    def load_checkpoint(cls, path: Union[str, Path], map_location: Any = "cpu") -> "DNA_LM":
        blob = torch.load(str(path), map_location=map_location, weights_only=False)
        config = DNA_LMConfig(**blob.get("config", {}))
        model = cls(config)
        model.load_state_dict(blob["state_dict"])
        return model


def build_rope_cache(head_dim: int, length: int, device="cpu"):
    return _rope_cache(head_dim, length, device)


class DNALMScorer:
    """将 DNA_LM 转换为 next-base 概率的流式适配器。"""

    def __init__(self, model: DNA_LM, context_window: Optional[int] = None,
                 temperature: float = 1.0, calibration=None, device: Optional[str] = None):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.model = model.eval()
        self.context_window = int(context_window or model.config.context_length)
        self.temperature = float(temperature)
        self.calibration = calibration
        self.device = device or str(next(model.parameters()).device)
        self._prefix: List[int] = []
        self._cache = None
        self._probs: Optional[Dict[str, float]] = None

    def reset(self) -> None:
        self._prefix = []
        self._cache = None
        self._probs = None

    def _probs_from(self, row: Tensor) -> Dict[str, float]:
        values = [float(row[BASE_TO_ID[b]]) / self.temperature for b in BASES]
        if self.calibration is not None:
            values = self.calibration.adjust(values, self._context())
        mx = max(values)
        ex = [pow(2.718281828459045, v - mx) for v in values]
        total = sum(ex)
        return {b: e / total for b, e in zip(BASES, ex)}

    def _context(self) -> str:
        return "".join(ID_TO_BASE.get(t, "N") for t in self._prefix)

    @torch.no_grad()
    def _prefill(self, tokens: List[int]) -> None:
        device = torch.device(self.device)
        input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
        logits, cache = self.model(input_ids, cache=None, use_cache=True)
        self._prefix = list(tokens)
        self._cache = cache
        self._probs = self._probs_from(logits[0, -1])

    @torch.no_grad()
    def _prefill_bos(self) -> None:
        device = torch.device(self.device)
        input_ids = torch.tensor([[BOS]], dtype=torch.long, device=device)
        logits, _ = self.model(input_ids, cache=None, use_cache=True)
        # BOS 是临时的空上下文提示：它不能泄漏到后续真实碱基所用的
        # KV cache 中，因此某个上下文字符串的概率只取决于该字符串本身。
        self._prefix = []
        self._cache = None
        self._probs = self._probs_from(logits[0, -1])

    @torch.no_grad()
    def _extend(self, tokens: List[int]) -> None:
        device = torch.device(self.device)
        for token in tokens:
            input_ids = torch.tensor([[token]], dtype=torch.long, device=device)
            logits, self._cache = self.model(input_ids, cache=self._cache, use_cache=True)
            self._prefix.append(token)
            self._probs = self._probs_from(logits[0, -1])

    def probabilities(self, context: str = "") -> Dict[str, float]:
        tokens = encode_bases(context)
        window = max(0, self.context_window)
        if window and len(tokens) > window:
            tokens = tokens[-window:]
        extendable = tokens[:len(self._prefix)] == self._prefix and len(tokens) >= len(self._prefix)
        if extendable and (self._prefix or self._cache is not None):
            self._extend(tokens[len(self._prefix):])
        elif tokens:
            self._prefill(tokens)
        else:
            self._prefill_bos()
        return dict(self._probs)

    __call__ = probabilities

    def metadata(self) -> Dict[str, Any]:
        config = {"context_window": self.context_window, "temperature": self.temperature,
                  "vocab_size": self.model.config.vocab_size, "model_version": self.model.config.version,
                  "calibration": None if self.calibration is None else self.calibration.metadata()}
        config["config_hash"] = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
        return config


__all__ = [
    "BASES", "PAD", "BOS", "EOS", "UNK", "BASE_TO_ID", "ID_TO_BASE", "VOCAB_SIZE",
    "encode_bases", "decode_ids", "DNA_LMConfig", "DNA_LM", "DNALMScorer",
    "build_rope_cache",
]

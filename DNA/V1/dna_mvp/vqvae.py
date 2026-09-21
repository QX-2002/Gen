"""最小化、自包含的 32x32 灰度 VQ-VAE。

MVP 采用固定的 4x 空间降采样（32x32 -> 8x8）、256 项、64 维的
codebook，以及 8-bit latent indices。本模块有意不依赖遗留的
:mod:`dna_image` 包。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F

__all__ = [
    "VQVAEConfig", "VQVAE", "VQModel", "VQVAEModel",
    "save_checkpoint", "load_checkpoint", "codebook_stats",
]


@dataclass(frozen=True)
class VQVAEConfig:
    """MVP 图像编解码器冻结的模型契约。"""

    input_size: int = 32
    input_channels: int = 1
    latent_size: int = 8
    codebook_size: int = 256
    embedding_dim: int = 64
    hidden_dim: int = 128
    beta: float = 0.25
    version: str = "dna_mvp_vqvae_v1"

    @property
    def downsample_factor(self) -> int:
        return self.input_size // self.latent_size

    @property
    def latent_count(self) -> int:
        return self.latent_size * self.latent_size

    def __post_init__(self) -> None:
        if self.input_size != 32 or self.input_channels != 1:
            raise ValueError("MVP VQ-VAE input must be 32x32 grayscale")
        if self.latent_size not in (4, 8) or self.downsample_factor not in (4, 8):
            raise ValueError("MVP latent grid must be 8x8 (4x downsample) or 4x4 (8x downsample)")
        if self.codebook_size != 256 or self.embedding_dim != 64:
            raise ValueError("MVP codebook must be size 256, dimension 64")
        if not 0 <= self.beta:
            raise ValueError("beta must be non-negative")


class VQVAE(nn.Module):
    """小型卷积 VQ-VAE，支持精确的离散 latent 往返。

    输入为取值于 ``[0, 1]`` 的浮点张量，形状为 ``(N,1,32,32)``（单张
    图像可省略 batch 维）。``encode`` 返回形如 ``(N,8,8)`` 的 uint8 类
    整数索引；``decode`` 接收这些索引，并仅用冻结的 model/codebook
    重建图像。
    """

    def __init__(self, config: Optional[VQVAEConfig] = None) -> None:
        super().__init__()
        self.config = config or VQVAEConfig()
        c = self.config
        h = c.hidden_dim
        n_down = int(round(__import__("math").log2(c.downsample_factor)))
        encode_layers = []
        ch_in = c.input_channels
        stage_channels = [h // 2] + [h] * (n_down - 1)
        for ch_out in stage_channels:
            encode_layers += [nn.Conv2d(ch_in, ch_out, 4, stride=2, padding=1), nn.ReLU(inplace=True)]
            ch_in = ch_out
        encode_layers.append(nn.Conv2d(ch_in, c.embedding_dim, 3, padding=1))
        self.encoder = nn.Sequential(*encode_layers)
        self.codebook = nn.Embedding(c.codebook_size, c.embedding_dim)
        decode_layers = [nn.Conv2d(c.embedding_dim, h, 3, padding=1), nn.ReLU(inplace=True)]
        ch_in = h
        for ch_out in ([h] * (n_down - 2) + [h // 2]):
            decode_layers += [nn.ConvTranspose2d(ch_in, ch_out, 4, stride=2, padding=1), nn.ReLU(inplace=True)]
            ch_in = ch_out
        decode_layers += [nn.ConvTranspose2d(ch_in, c.input_channels, 4, stride=2, padding=1), nn.Sigmoid()]
        self.decoder = nn.Sequential(*decode_layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.codebook.weight, -1.0 / self.config.codebook_size, 1.0 / self.config.codebook_size)

    @staticmethod
    def _batch_images(images: Tensor) -> Tuple[Tensor, bool]:
        squeezed = images.ndim == 3
        if squeezed:
            images = images.unsqueeze(0)
        if images.ndim != 4 or images.shape[1:] != (1, 32, 32):
            raise ValueError(f"expected (N,1,32,32) or (1,32,32), got {tuple(images.shape)}")
        return images, squeezed

    def encode_continuous(self, images: Tensor) -> Tensor:
        """返回形状为 ``(N,64,8,8)`` 的编码器向量。"""
        x, _ = self._batch_images(images)
        return self.encoder(x)

    def encode(self, images: Tensor) -> Tensor:
        """量化图像并返回精确的整数索引 ``(N,8,8)``。"""
        z = self.encode_continuous(images)
        flat = z.permute(0, 2, 3, 1).reshape(-1, self.config.embedding_dim)
        # 平方欧氏距离是确定性的，且避免产生大型广播张量。
        # argmin 在并列时选择最小的 code 索引。
        distances = flat.square().sum(1, keepdim=True) + self.codebook.weight.square().sum(1) - 2 * flat @ self.codebook.weight.t()
        indices = distances.argmin(dim=1).reshape(z.shape[0], self.config.latent_size, self.config.latent_size)
        return indices

    def quantize(self, z: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """返回 straight-through 量化向量、索引以及 VQ 损失。"""
        side = self.config.latent_size
        if z.ndim != 4 or z.shape[1:] != (self.config.embedding_dim, side, side):
            raise ValueError("expected encoder output shape (N,%d,%d,%d)" % (self.config.embedding_dim, side, side))
        flat = z.permute(0, 2, 3, 1).reshape(-1, self.config.embedding_dim)
        d = flat.square().sum(1, keepdim=True) + self.codebook.weight.square().sum(1) - 2 * flat @ self.codebook.weight.t()
        indices = d.argmin(1).reshape(z.shape[0], side, side)
        embedding = self.codebook(indices).permute(0, 3, 1, 2).contiguous()
        codebook_loss = F.mse_loss(embedding, z.detach())
        commitment_loss = F.mse_loss(z, embedding.detach())
        quantized = z + (embedding - z).detach()
        return quantized, indices, (codebook_loss, commitment_loss)

    def decode(self, indices: Tensor) -> Tensor:
        """在不重新编码的情况下解码索引；输出形状为 ``(N,1,32,32)``。"""
        single = indices.ndim == 2
        if single:
            indices = indices.unsqueeze(0)
        side = self.config.latent_size
        if indices.ndim != 3 or tuple(indices.shape[1:]) != (side, side):
            raise ValueError("expected indices (N,%d,%d) or (%d,%d), got %s" % (side, side, side, side, tuple(indices.shape)))
        if indices.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.long):
            raise TypeError("latent indices must be an integer tensor")
        indices = indices.to(device=self.codebook.weight.device, dtype=torch.long)
        if bool((indices < 0).any()) or bool((indices >= 256).any()):
            raise ValueError("latent index outside [0,255]")
        z = self.codebook(indices).permute(0, 3, 1, 2).contiguous()
        result = self.decoder(z)
        return result[0] if single else result

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        x, _ = self._batch_images(images)
        z = self.encoder(x)
        quantized, indices, (codebook_loss, commitment_loss) = self.quantize(z)
        reconstruction = self.decoder(quantized)
        recon_loss = F.mse_loss(reconstruction, x)
        loss = recon_loss + codebook_loss + self.config.beta * commitment_loss
        return {"reconstruction": reconstruction, "indices": indices,
                "loss": loss, "recon_loss": recon_loss,
                "codebook_loss": codebook_loss, "commitment_loss": commitment_loss}

    def codebook_stats(self, indices: Tensor) -> Dict[str, Any]:
        return codebook_stats(indices, self.config.codebook_size)

    def checkpoint_metadata(self) -> Dict[str, Any]:
        return {"format": "dna_mvp_vqvae_checkpoint", "version": self.config.version,
                "config": asdict(self.config), "normalization": {"input": "float32 [0,1]", "output": "float32 [0,1]"},
                "latent": {"grid": [self.config.latent_size, self.config.latent_size],
                           "count": self.config.latent_count, "index_dtype": "uint8"},
                "codebook": {"size": 256, "embedding_dim": 64}}

    def save_checkpoint(self, path: Union[str, Path], **extra_metadata: Any) -> Dict[str, Any]:
        metadata = self.checkpoint_metadata()
        metadata.update(extra_metadata)
        torch.save({"state_dict": self.state_dict(), "metadata": metadata}, str(path))
        return metadata

    @classmethod
    def load_checkpoint(cls, path: Union[str, Path], map_location: Any = "cpu") -> "VQVAE":
        blob = torch.load(str(path), map_location=map_location, weights_only=False)
        metadata = blob.get("metadata", {})
        cfg = VQVAEConfig(**metadata.get("config", {}))
        model = cls(cfg)
        model.load_state_dict(blob["state_dict"])
        return model


VQModel = VQVAE
VQVAEModel = VQVAE


def codebook_stats(indices: Tensor, codebook_size: int = 256) -> Dict[str, Any]:
    """计算使用情况、dead-code 数量、经验熵与概率。"""
    if indices.numel() == 0:
        raise ValueError("indices cannot be empty")
    vals = indices.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    if bool((vals < 0).any()) or bool((vals >= codebook_size).any()):
        raise ValueError("indices outside codebook range")
    counts = torch.bincount(vals, minlength=codebook_size).to(torch.float64)
    probs = counts / counts.sum()
    nonzero = probs > 0
    entropy = float(-(probs[nonzero] * torch.log2(probs[nonzero])).sum())
    used = int(nonzero.sum())
    return {"codebook_size": int(codebook_size), "total_indices": int(vals.numel()),
            "counts": counts.to(torch.int64).tolist(), "probabilities": probs.tolist(),
            "used_codes": used, "usage_rate": used / codebook_size,
            "dead_codes": codebook_size - used, "entropy_bits": entropy,
            "latent_payload_bits": int(vals.numel() * 8),
            "latent_payload_entropy_bits": entropy * vals.numel()}


def save_checkpoint(model: VQVAE, path: Union[str, Path], **metadata: Any) -> Dict[str, Any]:
    return model.save_checkpoint(path, **metadata)


def load_checkpoint(path: Union[str, Path], map_location: Any = "cpu") -> VQVAE:
    return VQVAE.load_checkpoint(path, map_location=map_location)

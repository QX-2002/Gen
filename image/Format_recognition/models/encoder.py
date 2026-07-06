"""
共享的字节流编码器 — 为 GAN 和扩散模型提供一致的字节到潜向量编码。

架构与 BMPReconstructor 的编码器相同（4 层 Conv1d），
但增加了 AdaptiveAvgPool1d 将参数从 207M 降到 ~1.2M，
使 CPU 训练成为可能。
"""

import torch
import torch.nn as nn

from config import Config


class ByteStreamEncoder(nn.Module):
    """
    将原始字节流编码为潜向量。

    输入: (B, 1, max_bytes) 浮点张量，值 [0, 255]
    输出: (B, latent_dim) 潜向量
    """

    def __init__(
        self,
        max_bytes: int = Config.MAX_BYTES,
        enc_channels: list = None,
        latent_dim: int = Config.LATENT_DIM,
    ):
        super().__init__()

        if enc_channels is None:
            enc_channels = Config.ENC_CHANNELS  # [32, 64, 128, 256]

        # 1D 卷积编码器（与 BMPReconstructor 一致）
        layers = []
        in_ch = 1
        for out_ch in enc_channels:
            layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
            ])
            in_ch = out_ch
        self.encoder = nn.Sequential(*layers)

        # 计算编码后的特征尺寸
        feat_size = max_bytes
        for _ in range(len(enc_channels)):
            feat_size = (feat_size - 1) // 2 + 1
        self.enc_channels = enc_channels[-1]
        self.enc_feat_size = feat_size

        # 全局池化 + 投影到潜空间
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(self.enc_channels, latent_dim)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        """
        参数:
            x: (B, 1, max_bytes) 浮点字节值张量 [0, 255]

        返回:
            latent: (B, latent_dim) 潜向量
        """
        x = self.encoder(x)                  # (B, C_enc, feat_size)
        x = self.global_pool(x).squeeze(-1)  # (B, C_enc)
        x = self.fc(x)                       # (B, latent_dim)
        x = self.activation(x)
        return x


if __name__ == '__main__':
    encoder = ByteStreamEncoder()
    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"ByteStreamEncoder 参数量: {total_params:,}")

    x = torch.randn(2, 1, Config.MAX_BYTES)
    out = encoder(x)
    print(f"输入: {x.shape} -> 输出: {out.shape}")

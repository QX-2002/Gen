"""
GAN 图像重建模型 — 条件生成对抗网络。

架构:
  - Generator: 字节流 -> 潜向量 -> 转置卷积解码器 -> 图像
  - Discriminator: 图像 -> 卷积分类 -> real/fake

生成器使用 ByteStreamEncoder 作为编码前端，
解码器与 BMPReconstructor 容量一致以确保公平对比。
"""

import torch
import torch.nn as nn

from config import Config
from models.encoder import ByteStreamEncoder


class Generator(nn.Module):
    """
    生成器：字节流 -> 图像。

    编码器: ByteStreamEncoder (4 层 Conv1d + 全局池化)
    解码器: ConvTranspose2d 将潜向量上采样到图像尺寸
    """

    def __init__(
        self,
        max_bytes: int = Config.MAX_BYTES,
        img_channels: int = Config.IMG_CHANNELS,
        img_size: int = Config.IMG_SIZE,
        latent_dim: int = Config.GAN_LATENT_DIM,
        dec_channels: list = None,
    ):
        super().__init__()

        self.img_channels = img_channels
        self.img_size = img_size

        if dec_channels is None:
            dec_channels = Config.DEC_CHANNELS  # [128, 64, 32]

        # 编码器
        self.encoder = ByteStreamEncoder(
            max_bytes=max_bytes,
            latent_dim=latent_dim,
        )

        # 从潜向量投影到初始特征图
        init_h = img_size // 4  # 32 -> 8
        self.fc = nn.Linear(latent_dim, dec_channels[0] * init_h * init_h)

        # 解码器（转置卷积）
        decoder_layers = []
        in_ch = dec_channels[0]
        for out_ch in dec_channels[1:]:
            decoder_layers.extend([
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ])
            in_ch = out_ch

        # 输出层
        decoder_layers.append(
            nn.Conv2d(in_ch, img_channels, kernel_size=3, padding=1)
        )
        decoder_layers.append(nn.Sigmoid())  # 输出 [0, 1]

        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        """
        参数:
            x: (B, 1, max_bytes) 浮点字节值张量

        返回:
            img: (B, C, H, W) 图像张量 [0, 1]
        """
        latent = self.encoder(x)  # (B, latent_dim)

        # 解码
        init_h = self.img_size // 4
        x = self.fc(latent)  # (B, dec_channels[0] * init_h * init_h)
        x = x.view(x.size(0), -1, init_h, init_h)
        x = self.decoder(x)  # (B, C, H, W)
        return x


class Discriminator(nn.Module):
    """
    判别器：图像 -> real/fake 概率。

    使用 5 层 Conv2d 逐步下采样，
    最终输出一个标量 logit。
    """

    def __init__(
        self,
        img_channels: int = Config.IMG_CHANNELS,
        img_size: int = Config.IMG_SIZE,
    ):
        super().__init__()

        channels = [img_channels, 64, 128, 256, 512]

        layers = []
        for i in range(len(channels) - 1):
            in_ch = channels[i]
            out_ch = channels[i + 1]
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(out_ch) if i > 0 else nn.Identity(),
                nn.LeakyReLU(0.2, inplace=True),
            ])

        # 最终层：输出单个 logit
        final_size = img_size // (2 ** (len(channels) - 1))  # 32 -> 2
        layers.append(nn.Conv2d(512, 1, kernel_size=final_size, stride=1, padding=0))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        """
        参数:
            x: (B, C, H, W) 图像张量 [0, 1]

        返回:
            out: (B, 1) real/fake logit
        """
        return self.model(x).view(x.size(0), -1)


class GANReconstructor(nn.Module):
    """
    GAN 图像重建器 — 封装 Generator + Discriminator。
    """

    def __init__(
        self,
        generator: nn.Module = None,
        discriminator: nn.Module = None,
    ):
        super().__init__()
        self.generator = generator or Generator()
        self.discriminator = discriminator or Discriminator()

    def forward(self, x):
        """仅通过生成器前向传播。"""
        return self.generator(x)


if __name__ == '__main__':
    G = Generator()
    D = Discriminator()
    print(f"Generator 参数量: {sum(p.numel() for p in G.parameters()):,}")
    print(f"Discriminator 参数量: {sum(p.numel() for p in D.parameters()):,}")

    x = torch.randn(2, 1, Config.MAX_BYTES)
    fake = G(x)
    print(f"输入: {x.shape} -> 生成: {fake.shape}")

    logits = D(fake)
    print(f"判别器输出: {logits.shape}")

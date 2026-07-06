"""
图像重建模型 — 从原始二进制流到图像像素。

模型：
1. BMPReconstructor：BMP 格式的自编码器（最简单的情况 — 线性映射）
   - 输入：原始 BMP 字节（含文件头）-> 输出：RGB 图像
   - 使用 1D-CNN 编码器 + 2D 转置 CNN 解码器

2. EndToEndReconstructor：端到端字节到像素映射
   - 更具挑战性：必须学习类似解压缩的变换
   - 最适合小图像（例如 MNIST 28x28）

3. GuidedReconstructor：利用格式分类器的预测结果
   选择合适的解码策略（深度学习 + 标准库）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from io import BytesIO

from config import Config
from utils.binary_utils import strip_bmp_header, format_from_bytes


class BMPReconstructor(nn.Module):
    """
    BMP 图像重建器 — 从原始 BMP 字节到 RGB 图像的自编码器。

    编码器将 1D 字节流压缩为潜在向量；
    解码器将潜在向量扩展为 2D RGB 图像。

    这对 BMP 效果很好，因为：
    - BMP 按线性方式存储像素数据（在固定的 54 字节文件头之后）
    - 字节和像素之间的关系几乎是线性的
    - 模型需要学习：忽略文件头、处理 BGR->RGB、
      处理自底向上的行顺序、以及 1D -> 2D 重塑
    """

    def __init__(
        self,
        max_bytes: int = Config.MAX_BYTES,
        img_channels: int = Config.IMG_CHANNELS,
        img_size: int = Config.IMG_SIZE,
        latent_dim: int = Config.LATENT_DIM,
        enc_channels: list = None,
        dec_channels: list = None,
    ):
        super().__init__()

        self.max_bytes = max_bytes
        self.img_channels = img_channels
        self.img_size = img_size
        self.latent_dim = latent_dim

        if enc_channels is None:
            enc_channels = Config.ENC_CHANNELS
        if dec_channels is None:
            dec_channels = Config.DEC_CHANNELS

        # ==================== 编码器（1D -> 潜在空间） ====================
        encoder_layers = []
        in_ch = 1  # 将字节流视为 1 通道信号
        for out_ch in enc_channels:
            encoder_layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
            ])
            in_ch = out_ch

        self.encoder = nn.Sequential(*encoder_layers)

        # 计算编码器压缩后的大小
        # 4 层 Conv1d(k=5, s=2, p=2)：每层 L_out = (L_in - 1) // 2 + 1
        self.enc_channels = enc_channels[-1]
        feat_size = max_bytes
        for _ in range(len(enc_channels)):
            feat_size = (feat_size - 1) // 2 + 1
        self.enc_feat_size = feat_size

        # 投影到潜在空间
        self.fc_enc = nn.Linear(self.enc_channels * self.enc_feat_size, latent_dim)

        # ==================== 解码器（潜在空间 -> 2D 图像） ====================
        # 从潜在空间开始，投影到特征图
        self.fc_dec = nn.Linear(latent_dim, dec_channels[0] * (img_size // 4) * (img_size // 4))

        decoder_layers = []
        in_ch = dec_channels[0]

        # 转置卷积层，从 (img_size//4) 上采样到 img_size
        for i, out_ch in enumerate(dec_channels[1:]):
            decoder_layers.extend([
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ])
            in_ch = out_ch

        # 最终层：生成图像
        decoder_layers.append(
            nn.Conv2d(in_ch, img_channels, kernel_size=3, padding=1)
        )
        # 使用 Tanh 输出 [-1,1] 或 Sigmoid 输出 [0,1]；基础数据集取值 [0,1]
        decoder_layers.append(nn.Sigmoid())

        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        """
        参数：
            x: (B, 1, max_bytes) 浮点型字节值张量 [0, 255]

        返回：
            recon: (B, C, H, W) 浮点型张量，取值 [0, 1]
        """
        # 编码
        x = self.encoder(x)  # (B, enc_channels, enc_feat_size)
        x = x.view(x.size(0), -1)  # (B, enc_channels * enc_feat_size)
        x = self.fc_enc(x)  # (B, latent_dim)

        # 解码
        x = self.fc_dec(x)  # (B, dec_channels[0] * (H/4) * (W/4))
        x = x.view(
            x.size(0), -1,
            self.img_size // 4,
            self.img_size // 4
        )
        x = self.decoder(x)  # (B, C, H, W)

        return x

    @torch.no_grad()
    def reconstruct(self, byte_stream: torch.Tensor):
        """
        从字节流重建单张图像。

        参数：
            byte_stream: (max_bytes,) 或 (1, max_bytes) 张量

        返回：
            img: (C, H, W) 张量，取值 [0, 1]
        """
        self.eval()
        if byte_stream.dim() == 1:
            byte_stream = byte_stream.unsqueeze(0).unsqueeze(0)
        elif byte_stream.dim() == 2:
            byte_stream = byte_stream.unsqueeze(0)
        output = self.forward(byte_stream.float())
        return output.squeeze(0)


class EndToEndReconstructor(nn.Module):
    """
    端到端字节到图像重建器。

    这是一个更具挑战性的模型，学习从原始字节到图像像素的完整映射，
    不依赖格式特定的解码器。最适合小图像（MNIST 28x28）。

    架构：仅编码器（无转置卷积），直接从潜在空间回归到像素。
    """

    def __init__(
        self,
        max_bytes: int = Config.MAX_BYTES,
        img_channels: int = Config.IMG_CHANNELS,
        img_size: int = Config.IMG_SIZE,
        latent_dim: int = Config.LATENT_DIM * 2,
    ):
        super().__init__()

        # 字节嵌入 + 1D 卷积编码器
        self.embedding = nn.Embedding(256, 8, padding_idx=0)

        self.encoder = nn.Sequential(
            nn.Conv1d(8, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

        # 直接回归到像素
        total_pixels = img_channels * img_size * img_size
        self.regressor = nn.Sequential(
            nn.Linear(256, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, total_pixels),
            nn.Sigmoid(),
        )

        self.img_channels = img_channels
        self.img_size = img_size

    def forward(self, x):
        """
        参数：
            x: (B, S) 长整型张量，字节值

        返回：
            recon: (B, C, H, W) 浮点型张量，取值 [0, 1]
        """
        x = self.embedding(x)              # (B, S, 8)
        x = x.permute(0, 2, 1)             # (B, 8, S)
        x = self.encoder(x).squeeze(-1)    # (B, 256)
        x = self.regressor(x)              # (B, C*H*W)
        x = x.view(-1, self.img_channels, self.img_size, self.img_size)
        return x


class GuidedReconstructor:
    """
    引导式重建器，利用格式检测 + 定向解码。

    策略：
    1. 使用格式分类器预测格式
    2. 对于 BMP：使用训练好的 BMPReconstructor
    3. 对于 JPEG/PNG：使用标准 PIL 解码器（可选修复）

    这种混合方法很实用：深度学习用于困难的识别任务，
    标准库用于可靠的解压缩。
    """

    def __init__(
        self,
        classifier: nn.Module = None,
        bmp_reconstructor: nn.Module = None,
        device: str = Config.DEVICE,
    ):
        self.classifier = classifier
        self.bmp_reconstructor = bmp_reconstructor
        self.device = device

    @torch.no_grad()
    def reconstruct(self, byte_tensor: torch.Tensor) -> dict:
        """
        使用引导式方法重建图像。

        参数：
            byte_tensor: (max_bytes,) 或 (1, max_bytes) 字节张量

        返回：
            包含 'format', 'image', 'confidence' 键的字典
        """
        results = {}

        # 步骤 1：识别格式
        if self.classifier is not None:
            # 准备输入
            if byte_tensor.dim() == 1:
                input_tensor = byte_tensor.unsqueeze(0).to(self.device)
            else:
                input_tensor = byte_tensor.to(self.device)

            logits = self.classifier(input_tensor)
            probs = F.softmax(logits, dim=-1)
            pred_idx = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred_idx].item()
            format_name = Config.FORMATS[pred_idx]
        else:
            # 尝试使用 magic 字节
            raw_bytes = byte_tensor.cpu().numpy().astype(np.uint8).tobytes()
            format_name = format_from_bytes(raw_bytes)
            confidence = 1.0 if format_name != 'unknown' else 0.0

        results['format'] = format_name
        results['confidence'] = confidence

        # 步骤 2：根据格式重建
        if format_name == 'bmp' and self.bmp_reconstructor is not None:
            self.bmp_reconstructor.eval()
            if byte_tensor.dim() == 1:
                bmp_input = byte_tensor.unsqueeze(0).unsqueeze(0).float().to(self.device)
            elif byte_tensor.dim() == 2:
                bmp_input = byte_tensor.unsqueeze(0).float().to(self.device)
            else:
                bmp_input = byte_tensor.float().to(self.device)

            img_out = self.bmp_reconstructor(bmp_input)
            results['image'] = img_out.squeeze(0).cpu()
            results['method'] = 'deep_learning'

        else:
            # 使用 PIL 解码器处理 JPEG/PNG
            raw_bytes = byte_tensor.cpu().numpy().astype(np.uint8).tobytes()
            try:
                pil_img = Image.open(BytesIO(raw_bytes))
                img_tensor = torch.from_numpy(
                    np.array(pil_img).transpose(2, 0, 1) / 255.0
                ).float()
                results['image'] = img_tensor
                results['method'] = 'standard_decoder'
            except Exception as e:
                results['image'] = None
                results['error'] = str(e)

        return results


class InpaintingGAN(nn.Module):
    """
    用于图像修复的简单 GAN — 修复损坏/缺失区域。
    （高级功能：针对部分解码失败的损坏 JPEG 流）

    这是一个占位/扩展点，供未来改进使用。
    生成器填补缺失区域；判别器判断真实程度。
    """

    def __init__(self, img_channels: int = 3, img_size: int = 32):
        super().__init__()

        # 生成器：类似 UNet
        self.encoder = nn.Sequential(
            nn.Conv2d(img_channels + 1, 64, 4, 2, 1),  # (B, 64, 16, 16)
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1),                # (B, 128, 8, 8)
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1),               # (B, 256, 4, 4)
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),      # (B, 128, 8, 8)
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),       # (B, 64, 16, 16)
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, img_channels, 4, 2, 1),  # (B, C, 32, 32)
            nn.Tanh(),
        )

    def forward(self, x, mask):
        """
        参数：
            x: 损坏的图像 (B, C, H, W)
            mask: 二值掩码 (B, 1, H, W)，1 = 缺失，0 = 完好

        返回：
            修复后的图像 (B, C, H, W)
        """
        inp = torch.cat([x, mask], dim=1)
        encoded = self.encoder(inp)
        decoded = self.decoder(encoded)
        # 仅填充掩码区域
        return x * (1 - mask) + decoded * mask


if __name__ == '__main__':
    # 测试 BMP 重建器
    model = BMPReconstructor(max_bytes=50000)
    print(f"BMPReconstructor 参数量：{sum(p.numel() for p in model.parameters()):,}")

    x = torch.randn(2, 1, 50000)
    out = model(x)
    print(f"输入形状：{x.shape} -> 输出形状：{out.shape}")

    # 测试端到端重建器
    model2 = EndToEndReconstructor()
    print(f"\nEndToEndReconstructor 参数量：{sum(p.numel() for p in model2.parameters()):,}")

    x2 = torch.randint(0, 256, (2, 50000), dtype=torch.long)
    out2 = model2(x2)
    print(f"输入形状：{x2.shape} -> 输出形状：{out2.shape}")

    # 测试修复 GAN
    model3 = InpaintingGAN()
    print(f"\nInpaintingGAN 参数量：{sum(p.numel() for p in model3.parameters()):,}")

    x3 = torch.randn(2, 3, 32, 32)
    mask = torch.randn(2, 1, 32, 32) > 0.5
    out3 = model3(x3, mask.float())
    print(f"输入形状：{x3.shape} -> 输出形状：{out3.shape}")

    print("\n所有模型测试通过！")

"""
FormatClassifier — 二进制流格式识别的深度学习模型。

架构：
    Embedding(256) -> 1D-CNN 层 -> GlobalPool -> FC -> Softmax

受 MalConv（Raff 等人，2018）用于原始字节流恶意软件分类的思路启发。
该模型读取原始字节（0-255），学习从文件结构和统计模式中
识别图像格式（JPEG vs PNG vs BMP）。

关键设计选择：
  - Embedding 层将每个字节（256 词汇量）映射为稠密向量
  - 1D 卷积捕获局部字节模式（magic 字节、标记）
  - 全局池化处理变长输入
  - 模型可以同时利用 magic 字节和统计熵模式
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class FormatClassifier(nn.Module):
    """
    二进制流格式分类器 — 从原始字节识别图像格式。

    输入：  (batch_size, seq_len)  字节值 [0, 255] 的 uint8
    输出：  (batch_size, num_classes) 关于 [JPEG, PNG, BMP] 的 logits
    """

    def __init__(
        self,
        vocab_size: int = 256,
        embed_dim: int = Config.EMBED_DIM,
        num_classes: int = Config.NUM_CLASSES,
        conv1_channels: int = Config.CONV1_CHANNELS,
        conv2_channels: int = Config.CONV2_CHANNELS,
        conv3_channels: int = Config.CONV3_CHANNELS,
        fc_dim: int = Config.FC1_DIM,
        dropout: float = Config.DROPOUT,
    ):
        super().__init__()

        # 字节嵌入：每个字节 0-255 -> 稠密向量
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # 1D 卷积层，用于捕获局部字节模式
        self.conv1 = nn.Conv1d(embed_dim, conv1_channels, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(conv1_channels)

        self.conv2 = nn.Conv1d(conv1_channels, conv2_channels, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(conv2_channels)

        self.conv3 = nn.Conv1d(conv2_channels, conv3_channels, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(conv3_channels)

        # 全局池化：为变长输入生成固定大小的表示
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # 分类器头部
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(conv3_channels, fc_dim)
        self.fc2 = nn.Linear(fc_dim, num_classes)

    def forward(self, x):
        """
        参数：
            x: (B, S) 长整型张量，字节值 [0, 255]

        返回：
            logits: (B, num_classes) 未归一化的类别分数
        """
        # 嵌入字节：(B, S) -> (B, S, embed_dim)
        x = self.embedding(x)

        # 为 Conv1d 调整维度：(B, embed_dim, S)
        x = x.permute(0, 2, 1)

        # 卷积块 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.max_pool1d(x, kernel_size=2)

        # 卷积块 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.max_pool1d(x, kernel_size=2)

        # 卷积块 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)

        # 全局池化：(B, C, S) -> (B, C)
        x = self.global_pool(x).squeeze(-1)

        # 分类器
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x

    def predict(self, x):
        """返回预测的类别索引。"""
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)

    def predict_proba(self, x):
        """返回类别概率。"""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)


class MalConvStyle(nn.Module):
    """
    受原始 MalConv 架构启发的替代分类器。
    使用更大的卷积核和基于步长的下采样。

    参考：
        Raff 等人, "Malware Detection by Eating a Whole EXE", 2018
    """

    def __init__(
        self,
        vocab_size: int = 256,
        embed_dim: int = 8,
        num_classes: int = 3,
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # MalConv 风格：大卷积核 + 基于步长的下采样
        self.conv1 = nn.Conv1d(embed_dim, 128, kernel_size=500, stride=500, padding=0)
        self.conv2 = nn.Conv1d(128, 128, kernel_size=500, stride=500, padding=0)

        self.global_pool = nn.AdaptiveMaxPool1d(1)

        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.embedding(x)             # (B, S, 8)
        x = x.permute(0, 2, 1)            # (B, 8, S)
        x = F.relu(self.conv1(x))         # (B, 128, S/500)
        x = F.relu(self.conv2(x))         # (B, 128, S/250000)
        x = self.global_pool(x).squeeze(-1)
        x = self.fc(x)
        return x


if __name__ == '__main__':
    # 测试分类器
    model = FormatClassifier()
    print(f"FormatClassifier 参数量：{sum(p.numel() for p in model.parameters()):,}")

    # 使用随机字节进行前向传播
    x = torch.randint(0, 256, (4, 50000), dtype=torch.long)
    out = model(x)
    print(f"输入形状：{x.shape}, 输出形状：{out.shape}")
    print(f"输出值：{out}")

    # MalConv 风格测试
    model2 = MalConvStyle()
    print(f"\nMalConvStyle 参数量：{sum(p.numel() for p in model2.parameters()):,}")
    out2 = model2(x)
    print(f"MalConv 输出形状：{out2.shape}")

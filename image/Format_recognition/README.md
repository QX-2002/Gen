# Binary Stream Recognition & Image Reconstruction

基于深度学习的**未知格式二进制流识别与图像还原系统**。

## 📋 项目概述

输入一段无格式说明的原始二进制字节流，系统能够：
1. **格式识别** — 判断它是 JPEG、PNG 还是 BMP 图片格式
2. **图像还原** — 从原始字节流中重建出可视图像

### 核心架构

- **FormatClassifier** (1D-CNN 分类器) — 受 MalConv 启发，对原始字节流做 Embedding + 一维卷积 + 全局池化
- **BMPReconstructor** (自编码器) — 1D-CNN 编码器 + 2D 转置卷积解码器，实现 BMP 字节流到图像的端到端映射
- **GANReconstructor** (对抗生成网络) — 生成器 + 判别器对抗训练，L1 + 对抗损失联合优化
- **DiffusionReconstructor** (扩散模型) — 以字节编码为条件的 DDPM/DDIM 去噪扩散概率模型
- **GuidedReconstructor** (混合方法) — 分类器判定格式后，BMP 用深度学习模型，JPEG/PNG 用标准库解码

## 🚀 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行模式

```bash
# 快速演示（生成数据集并测试）
python main.py --mode demo

# 训练格式分类器
python main.py --mode train_classifier

# 训练 BMP 图像重建器（自编码器）
python main.py --mode train_reconstructor

# 训练 GAN 图像重建器
python main.py --mode train_gan

# 训练扩散模型图像重建器
python main.py --mode train_diffusion

# 评估已训练模型
python main.py --mode evaluate

# 对比所有重建方法（AE vs GAN vs Diffusion）
python main.py --mode compare

# 对单个文件进行推理
python main.py --mode infer --file <binary_file_path>
```

## 📁 项目结构

```
Gen/
├── main.py                   # 主入口 CLI
├── config.py                 # 全局配置和超参数
├── requirements.txt          # Python 依赖
├── evaluate.py               # 评估脚本（精度、PSNR、SSIM）
├── compare_models.py         # 三模型重建方法对比
├── data/
│   └── dataset.py            # 二进制流数据集生成
├── models/
│   ├── classifier.py         # FormatClassifier（1D-CNN）
│   ├── reconstructor.py      # BMP/End-to-End/Guided 重建器
│   ├── encoder.py            # ByteStreamEncoder（共享 1D-CNN 编码器）
│   ├── gan.py                # GAN 生成器 + 判别器
│   └── diffusion.py          # 扩散模型（UNet + DDPM/DDIM 调度器）
├── train/
│   ├── train_classifier.py   # 分类器训练
│   ├── train_reconstructor.py# BMP 重建器训练
│   ├── train_gan.py          # GAN 训练
│   └── train_diffusion.py    # 扩散模型训练
├── utils/
│   └── binary_utils.py       # 字节流处理工具函数
└── outputs/                  # 训练产出（模型权重、可视化结果、对比图）
    ├── classifier/
    ├── reconstructor/
    ├── gan/
    ├── diffusion/
    ├── logs/
    └── comparison/
```

## 🧠 模型详解

### FormatClassifier

```
原始字节 (0-255) → Embedding(256→16) → Conv1D×3 → GlobalPool → FC → [JPEG, PNG, BMP]
```

- 输入：变长原始字节流（填充/截断到固定长度）
- 输出：三类概率分布
- 设计思路：每字节映射为稠密向量，1D-CNN 捕捉文件头魔数和统计熵模式

### BMPReconstructor (Autoencoder)

```
BMP 字节流 (1D) → Conv1D Encoder → 潜向量 → FC → ConvTranspose2D Decoder → RGB 图像 (2D)
```

- BMP 是未压缩格式，像素与字节间呈近线性关系
- 模型需学习：跳过 54 字节文件头、BGR→RGB 转换、自底向上行序、1D→2D 形状变换
- 损失函数：MSE

### GANReconstructor

```
                     ┌── Discriminator ──→ real/fake
                     │
BMP 字节流 → ByteStreamEncoder → Generator (ConvTranspose2D) → RGB 图像
```

- **生成器**：ByteStreamEncoder（4 层 Conv1d + 全局池化）→ 转置卷积解码器 → 图像
- **判别器**：5 层 Conv2d (64→128→256→512→1)，LeakyReLU，输出 real/fake logit
- **损失函数**：L1 Loss × 100 + BCE Adversarial Loss
- **优化器**：G: Adam(lr=1e-4), D: Adam(lr=4e-4)，交替训练
- 生成器架构与 BMPReconstructor 容量一致，确保公平对比

### DiffusionReconstructor (DDPM/DDIM)

```
BMP 字节流 → ByteStreamEncoder → 条件向量 ──┐
                                              ├──→ UNetDenoiser → 预测噪声 ε → 去噪 → 图像
带噪图像 x_t + 时间步 t ──────────────────────┘
```

- **训练**：采样随机 t，对原图加噪 x_t = √ᾱ_t·x₀ + √(1-ᾱ_t)·ε，UNet 预测 ε，MSE Loss
- **UNet**：3 级下采样/上采样，每级 ResBlock + FiLM 条件注入，中间层加 Self-Attention
- **调度器**：线性 beta 调度 (1e-4 → 0.02)，T=200
- **采样**：DDPM（200 步完整去噪）或 DDIM（50 步快速采样，η=0 确定性）
- **条件注入**：字节流经 ByteStreamEncoder 编码后，通过 FiLM（仿射变换）调制 UNet 特征图

### ByteStreamEncoder（共享编码器）

```
Conv1d(1→32) → BN → ReLU → Conv1d(32→64) → BN → ReLU →
Conv1d(64→128) → BN → ReLU → Conv1d(128→256) → BN → ReLU →
AdaptiveAvgPool1d → Linear(256, latent_dim) → ReLU
```

作为 GAN 和扩散模型的共用前端，与 BMPReconstructor 的编码器架构一致（4 层 Conv1d），
通过全局池化将参数量从 207M 降至 ~1.2M，使 CPU 训练成为可能。

## 📊 数据流

```
CIFAR-10/MNIST 图像
    │
    ├──→ 保存为 JPEG → 读取原始字节 → (bytes, label='jpeg', image)
    ├──→ 保存为 PNG  → 读取原始字节 → (bytes, label='png',  image)
    └──→ 保存为 BMP  → 读取原始字节 → (bytes, label='bmp',  image)
```

## 🔬 评估指标

- **分类**: Accuracy、Per-class 准确率、混淆矩阵
- **重建**: MSE (均方误差)、PSNR (峰值信噪比)、SSIM (结构相似性)
- **对比**: `python main.py --mode compare` 在相同测试样本上并排输出 AE vs GAN vs Diffusion 的 PSNR/SSIM 数值表和可视化网格

## 📝 参考

- Raff et al., "Malware Detection by Eating a Whole EXE" (MalConv, 2018)
- Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation" (2015)
- Goodfellow et al., "Generative Adversarial Nets" (2014)
- Ho et al., "Denoising Diffusion Probabilistic Models" (DDPM, 2020)
- Song et al., "Denoising Diffusion Implicit Models" (DDIM, 2021)

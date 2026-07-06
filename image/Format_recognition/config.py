"""
二进制流识别与图像重建项目的全局配置。
所有超参数和路径集中在此处，便于调参。
"""

import torch
import os

class Config:
    # ==================== 数据集 ====================
    DATASET_NAME = 'cifar10'          # 'cifar10' 或 'mnist'
    DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
    IMG_SIZE = 32 if DATASET_NAME == 'cifar10' else 28
    IMG_CHANNELS = 3 if DATASET_NAME == 'cifar10' else 1
    NUM_SAMPLES = 20000               # 每种格式的图片数量
    MAX_BYTES = 50000                 # 二进制流的固定长度（填充/截断）

    # ==================== 图像格式 ====================
    FORMATS = ['jpeg', 'png', 'bmp']
    NUM_CLASSES = len(FORMATS)
    FORMAT_LABEL_MAP = {fmt: i for i, fmt in enumerate(FORMATS)}

    # JPEG 压缩质量（越低压缩越大，重建越难）
    JPEG_QUALITY = 90

    # ==================== 训练参数 ====================
    BATCH_SIZE = 128
    EPOCHS_CLASSIFIER = 30
    EPOCHS_RECONSTRUCTOR = 100
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-5
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 5           
    SEED = 42

    # ==================== 分类器模型 ====================
    EMBED_DIM = 16            # 字节嵌入维度
    CONV1_CHANNELS = 64
    CONV2_CHANNELS = 128
    CONV3_CHANNELS = 256
    FC1_DIM = 128
    DROPOUT = 0.3

    # ==================== 重建器模型 ====================
    LATENT_DIM = 256
    ENC_CHANNELS = [32, 64, 128, 256]
    DEC_CHANNELS = [128, 64, 32]

    # ==================== 路径配置 ====================
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
    CLASSIFIER_CKPT = os.path.join(OUTPUT_DIR, 'classifier', 'best_classifier.pth')
    RECONSTRUCTOR_CKPT = os.path.join(OUTPUT_DIR, 'reconstructor', 'best_reconstructor.pth')
    RECONSTRUCTOR_CKPT_BMP = os.path.join(OUTPUT_DIR, 'reconstructor', 'best_reconstructor_bmp.pth')
    LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')

     # ==================== GAN ====================
    GAN_LATENT_DIM = 256
    GAN_LR_G = 1e-4               # 生成器学习率
    GAN_LR_D = 4e-4               # 判别器学习率
    GAN_L1_LAMBDA = 100           # L1 损失权重
    GAN_N_CRITIC = 1              # 每轮判别器更新次数
    EPOCHS_GAN = 50
    GAN_CKPT_DIR = os.path.join(OUTPUT_DIR, 'gan')
    GAN_CKPT = os.path.join(GAN_CKPT_DIR, 'best_gan.pth')

    # ==================== Diffusion ====================
    DIFF_LATENT_DIM = 256
    DIFF_T = 200                  # 扩散步数
    DIFF_BETA_START = 1e-4
    DIFF_BETA_END = 0.02
    DIFF_SAMPLE_STEPS = 50        # DDIM 采样步数
    EPOCHS_DIFFUSION = 50
    DIFF_CKPT_DIR = os.path.join(OUTPUT_DIR, 'diffusion')
    DIFF_CKPT = os.path.join(DIFF_CKPT_DIR, 'best_diffusion.pth')

    # ==================== Visualization ====================
    SAMPLE_INFERENCE_DIR = os.path.join(OUTPUT_DIR, 'inference_samples')
    COMPARISON_DIR = os.path.join(OUTPUT_DIR, 'comparison')

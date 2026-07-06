"""
BMP 重建器（自编码器）的训练脚本。

本脚本：
1. 生成二进制流数据集（仅 BMP 格式）
2. 训练 BMPReconstructor 将原始字节映射为图像
3. 保存最佳模型
4. 可视化重建结果

用法：
    python train/train_reconstructor.py
"""

import os
import sys
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

# 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import Config
from data.dataset import BinaryStreamDataset, collate_binary_streams
from models.reconstructor import BMPReconstructor


def filter_bmp_subset(dataset, max_samples=Config.NUM_SAMPLES):
    """
    将数据集过滤为仅包含 BMP 样本。

    BMP 样本的索引位置：label = Config.FORMATS.index('bmp') = 2
    数据集的组织方式为：
    [img0_jpeg, img0_png, img0_bmp, img1_jpeg, img1_png, img1_bmp, ...]
    对每张图片，格式顺序为：jpeg, png, bmp
    """
    fmt_idx = Config.FORMATS.index('bmp')
    n_formats = len(Config.FORMATS)
    bmp_indices = list(range(fmt_idx, len(dataset), n_formats))
    bmp_indices = bmp_indices[:max_samples]
    return Subset(dataset, bmp_indices)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
) -> float:
    """训练一个 epoch。"""
    model.train()
    running_loss = 0.0

    pbar = tqdm(loader, desc=f"训练 Epoch {epoch}")
    for batch_idx, (bytes_t, _, img_t) in enumerate(pbar):
        # 准备输入：字节数据作为浮点数 (B, 1, S) S是0，1序列长度
        inputs = bytes_t.float().unsqueeze(1).to(device)  # (B, 1, S)
        targets = img_t.to(device)  # (B, C, H, W)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.6f}'})

        global_step = epoch * len(loader) + batch_idx
        writer.add_scalar('ReconTrain/batch_loss', loss.item(), global_step)

    avg_loss = running_loss / len(loader)
    writer.add_scalar('ReconTrain/epoch_loss', avg_loss, epoch)

    return avg_loss


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
) -> tuple:
    """验证并返回 (loss, samples_visualization)。"""
    model.eval()
    running_loss = 0.0
    psnr_values = []

    # 保存一些样本用于可视化
    viz_samples = []

    for batch_idx, (bytes_t, _, img_t) in enumerate(tqdm(loader, desc="验证")):
        inputs = bytes_t.float().unsqueeze(1).to(device)
        targets = img_t.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)
        running_loss += loss.item()

        # 计算 PSNR（峰值信噪比）
        mse = F.mse_loss(outputs, targets).item()
        if mse > 0:
            psnr = 10 * np.log10(1.0 / mse)
        else:
            psnr = 100.0  # 完美重建
        psnr_values.append(psnr)

        # 保存前 4 个样本用于可视化
        if len(viz_samples) < 4 and batch_idx == 0:
            for i in range(min(4, inputs.size(0))):
                viz_samples.append({
                    'input_bytes': bytes_t[i],
                    'target': img_t[i],
                    'output': outputs[i].cpu(),
                })

    avg_loss = running_loss / len(loader)
    avg_psnr = np.mean(psnr_values)

    writer.add_scalar('ReconVal/loss', avg_loss, epoch)
    writer.add_scalar('ReconVal/psnr', avg_psnr, epoch)

    # 记录图像到 TensorBoard
    for i, sample in enumerate(viz_samples):
        writer.add_image(f'ReconVal/target_{i}', sample['target'], epoch)
        writer.add_image(f'ReconVal/recon_{i}', sample['output'], epoch)

    return avg_loss, avg_psnr, viz_samples


def visualize_reconstruction(
    samples: list,
    save_path: str,
    epoch: int,
):
    """创建原始图像与重建图像的对比图。"""
    n = min(len(samples), 4)
    fig, axes = plt.subplots(2, n, figsize=(n * 3, 6))

    if n == 1:
        axes = axes.reshape(2, 1)

    for i in range(n):
        target = samples[i]['target'].cpu()
        output = samples[i]['output'].cpu()

        # 反归一化：限制到 [0,1]
        target = torch.clamp(target, 0, 1)
        output = torch.clamp(output, 0, 1)

        # 转换为 numpy 用于显示
        if target.shape[0] == 1:
            target_img = target.squeeze(0).numpy()
            output_img = output.squeeze(0).numpy()
            cmap = 'gray'
        else:
            target_img = target.permute(1, 2, 0).numpy()
            output_img = output.permute(1, 2, 0).numpy()
            cmap = None

        # 原始图像
        axes[0, i].imshow(target_img, cmap=cmap)
        axes[0, i].set_title('原始图像')
        axes[0, i].axis('off')

        # 重建图像
        axes[1, i].imshow(output_img, cmap=cmap)
        axes[1, i].set_title('重建图像')
        axes[1, i].axis('off')

    plt.suptitle(f'BMP 重建结果 — Epoch {epoch}')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    """BMP 重建器的主训练循环。"""
    import torch.nn.functional as F  # validate 函数内部需要使用

    print("=" * 60)
    print("  BMP 图像重建器训练")
    print("=" * 60)
    print(f"  设备：{Config.DEVICE}")
    print(f"  数据集：{Config.DATASET_NAME}")
    print(f"  图像尺寸：{Config.IMG_SIZE}x{Config.IMG_SIZE}")
    print(f"  通道数：{Config.IMG_CHANNELS}")
    print(f"  训练轮数：{Config.EPOCHS_RECONSTRUCTOR}")
    print("=" * 60)

    # 创建输出目录
    os.makedirs(os.path.dirname(Config.RECONSTRUCTOR_CKPT_BMP), exist_ok=True)
    os.makedirs(Config.SAMPLE_INFERENCE_DIR, exist_ok=True)
    log_dir = os.path.join(Config.LOG_DIR, 'reconstructor')
    writer = SummaryWriter(log_dir)

    # 设置随机种子
    torch.manual_seed(Config.SEED)
    np.random.seed(Config.SEED)

    # 生成数据集（仅 BMP）
    print("\n[1/4] 正在生成 BMP 数据集...")
    full_dataset = BinaryStreamDataset(
        train=True,
        num_samples_per_format=Config.NUM_SAMPLES,
    )
    bmp_dataset = filter_bmp_subset(full_dataset, max_samples=Config.NUM_SAMPLES)
    print(f"  总 BMP 样本数：{len(bmp_dataset)}")

    # 划分训练/验证集
    val_size = int(len(bmp_dataset) * 0.15)
    train_size = len(bmp_dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        bmp_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(Config.SEED)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=Config.BATCH_SIZE,
        shuffle=True, collate_fn=collate_binary_streams,
        num_workers=Config.NUM_WORKERS,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=Config.BATCH_SIZE,
        shuffle=False, collate_fn=collate_binary_streams,
        num_workers=Config.NUM_WORKERS,
    )

    print(f"  训练样本数：{train_size}, 验证样本数：{val_size}")

    # 创建模型
    print("\n[2/4] 正在创建模型...")
    model = BMPReconstructor(
        max_bytes=Config.MAX_BYTES,
        img_channels=Config.IMG_CHANNELS,
        img_size=Config.IMG_SIZE,
    ).to(Config.DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  总参数量：{total_params:,}")

    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY,
    )

    # 训练循环
    print("\n[3/4] 正在训练...")
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    val_psnrs = []

    for epoch in range(1, Config.EPOCHS_RECONSTRUCTOR + 1):
        print(f"\n{'─' * 50}")
        print(f"  Epoch {epoch}/{Config.EPOCHS_RECONSTRUCTOR}")

        # 训练
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer,
            Config.DEVICE, epoch, writer,
        )
        train_losses.append(train_loss)

        # 验证
        val_loss, val_psnr, viz_samples = validate(
            model, val_loader, criterion, Config.DEVICE, epoch, writer,
        )
        val_losses.append(val_loss)
        val_psnrs.append(val_psnr)

        print(f"  训练损失：{train_loss:.6f}")
        print(f"  验证损失：{val_loss:.6f} | PSNR：{val_psnr:.2f} dB")

        # 保存可视化结果
        if epoch % 10 == 0 or epoch == 1 or epoch == Config.EPOCHS_RECONSTRUCTOR:
            viz_path = os.path.join(Config.SAMPLE_INFERENCE_DIR, f'recon_epoch_{epoch}.png')
            visualize_reconstruction(viz_samples, viz_path, epoch)
            print(f"  可视化结果已保存至 {viz_path}")

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_psnr': val_psnr,
                'config': {
                    'model': 'BMPReconstructor',
                    'max_bytes': Config.MAX_BYTES,
                    'img_channels': Config.IMG_CHANNELS,
                    'img_size': Config.IMG_SIZE,
                }
            }, Config.RECONSTRUCTOR_CKPT_BMP)
            print(f"  ✓ 模型已保存（最佳验证损失：{best_val_loss:.6f}）")

    # 保存最终模型
    torch.save({
        'epoch': Config.EPOCHS_RECONSTRUCTOR,
        'model_state_dict': model.state_dict(),
        'val_loss': val_loss,
        'val_psnr': val_psnr,
    }, os.path.join(os.path.dirname(Config.RECONSTRUCTOR_CKPT_BMP), 'final_reconstructor.pth'))

    writer.close()
    print(f"\n{'=' * 60}")
    print(f"  训练完成！")
    print(f"  最佳验证损失：{best_val_loss:.6f}")
    print(f"  最佳验证 PSNR：{max(val_psnrs):.2f} dB")
    print(f"  模型保存至：{Config.RECONSTRUCTOR_CKPT_BMP}")
    print(f"  重建样本目录：{Config.SAMPLE_INFERENCE_DIR}")
    print(f"{'=' * 60}")

    return best_val_loss


if __name__ == '__main__':
    main()

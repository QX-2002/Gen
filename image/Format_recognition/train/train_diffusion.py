"""
扩散模型图像重建器的训练脚本。

标准 DDPM 训练：
  1. 采样随机时间步 t ~ Uniform(0, T-1)
  2. 对目标图像加噪声: x_t = √ᾱ_t · x₀ + √(1-ᾱ_t) · ε
  3. UNet 以 (x_t, t, 字节编码) 为条件预测噪声 ε
  4. MSE loss 优化

用法:
    python train/train_diffusion.py
"""

import os
import sys
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import Config
from data.dataset import BinaryStreamDataset, collate_binary_streams
from models.diffusion import UNetDenoiser, DiffusionReconstructor, NoiseScheduler
from models.encoder import ByteStreamEncoder


def filter_bmp_subset(dataset, max_samples=Config.NUM_SAMPLES):
    """仅保留 BMP 样本。"""
    fmt_idx = Config.FORMATS.index('bmp')
    n_formats = len(Config.FORMATS)
    bmp_indices = list(range(fmt_idx, len(dataset), n_formats))
    bmp_indices = bmp_indices[:max_samples]
    return Subset(dataset, bmp_indices)


def train_one_epoch(
    model: DiffusionReconstructor,
    loader,
    optimizer,
    device,
    epoch,
    writer,
):
    """
    训练一个 epoch 的扩散模型。

    每个批次:
      1. 编码字节流 -> cond
      2. 采样随机 t
      3. 对目标图像加噪声
      4. UNet 预测噪声 -> MSE loss
    """
    model.train()
    running_loss = 0.0

    scheduler = model.scheduler
    pbar = tqdm(loader, desc=f"Diffusion Epoch {epoch}")

    for batch_idx, (bytes_t, _, img_t) in enumerate(pbar):
        B = bytes_t.size(0)

        # 准备数据
        inputs = bytes_t.float().unsqueeze(1).to(device)  # (B, 1, S)
        targets = img_t.to(device)                        # (B, C, H, W)

        # 编码字节为条件向量
        with torch.no_grad():
            cond = model.encoder(inputs)

        # 采样时间步
        t = scheduler.sample_timesteps(B)

        # 加噪
        noise = torch.randn_like(targets)
        x_t = scheduler.add_noise(targets, noise, t)

        # 预测噪声
        noise_pred = model.unet(x_t, t, cond)

        # MSE loss
        loss = F.mse_loss(noise_pred, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.6f}'})

        global_step = epoch * len(loader) + batch_idx
        writer.add_scalar('Diff/Train_batch_loss', loss.item(), global_step)

    avg_loss = running_loss / len(loader)
    writer.add_scalar('Diff/Train_epoch_loss', avg_loss, epoch)

    return avg_loss


@torch.no_grad()
def validate(
    model: DiffusionReconstructor,
    loader,
    device,
    epoch,
    writer,
    num_sample_steps=10,
):
    """
    验证: 通过采样重建图像并计算 PSNR/L1。
    使用少量 DDIM 步数加速验证。
    """
    model.eval()
    running_l1 = 0.0
    psnr_values = []
    viz_samples = []

    for batch_idx, (bytes_t, _, img_t) in enumerate(tqdm(loader, desc="验证")):
        inputs = bytes_t.float().unsqueeze(1).to(device)
        targets = img_t.to(device)

        # 采样重建
        outputs = model.sample(inputs, num_steps=num_sample_steps, method='ddim')

        l1 = F.l1_loss(outputs, targets).item()
        running_l1 += l1

        mse = F.mse_loss(outputs, targets).item()
        if mse > 0:
            psnr = 10 * np.log10(1.0 / mse)
        else:
            psnr = 100.0
        psnr_values.append(psnr)

        if len(viz_samples) < 4 and batch_idx == 0:
            for i in range(min(4, inputs.size(0))):
                viz_samples.append({
                    'target': img_t[i],
                    'output': outputs[i].cpu(),
                })

    avg_l1 = running_l1 / len(loader)
    avg_psnr = np.mean(psnr_values)

    writer.add_scalar('Diff/Val_L1', avg_l1, epoch)
    writer.add_scalar('Diff/Val_PSNR', avg_psnr, epoch)

    for i, sample in enumerate(viz_samples):
        writer.add_image(f'Diff/Val_target_{i}', sample['target'], epoch)
        writer.add_image(f'Diff/Val_recon_{i}', sample['output'], epoch)

    return avg_l1, avg_psnr, viz_samples


def visualize_reconstruction(samples, save_path, epoch):
    """原始图像与重建图像的对比图。"""
    n = min(len(samples), 4)
    fig, axes = plt.subplots(2, n, figsize=(n * 3, 6))
    if n == 1:
        axes = axes.reshape(2, 1)

    for i in range(n):
        target = torch.clamp(samples[i]['target'], 0, 1)
        output = torch.clamp(samples[i]['output'], 0, 1)

        if target.shape[0] == 1:
            axes[0, i].imshow(target.squeeze(0).numpy(), cmap='gray')
            axes[1, i].imshow(output.squeeze(0).numpy(), cmap='gray')
        else:
            axes[0, i].imshow(target.permute(1, 2, 0).numpy())
            axes[1, i].imshow(output.permute(1, 2, 0).numpy())
        axes[0, i].set_title('原始'); axes[0, i].axis('off')
        axes[1, i].set_title('扩散重建'); axes[1, i].axis('off')

    plt.suptitle(f'扩散模型重建结果 — Epoch {epoch}')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    print("=" * 60)
    print("  扩散模型图像重建器训练")
    print("=" * 60)
    print(f"  设备: {Config.DEVICE}")
    print(f"  数据集: {Config.DATASET_NAME}")
    print(f"  扩散步数 T: {Config.DIFF_T}")
    print(f"  轮数: {Config.EPOCHS_DIFFUSION}")
    print(f"  验证采样步数: {Config.DIFF_SAMPLE_STEPS}")
    print("=" * 60)

    os.makedirs(Config.DIFF_CKPT_DIR, exist_ok=True)
    os.makedirs(Config.SAMPLE_INFERENCE_DIR, exist_ok=True)
    log_dir = os.path.join(Config.LOG_DIR, 'diffusion')
    writer = SummaryWriter(log_dir)

    torch.manual_seed(Config.SEED)
    np.random.seed(Config.SEED)

    # 数据集
    print("\n[1/5] 正在生成 BMP 数据集...")
    full_dataset = BinaryStreamDataset(
        train=True,
        num_samples_per_format=Config.NUM_SAMPLES,
    )
    bmp_dataset = filter_bmp_subset(full_dataset, max_samples=Config.NUM_SAMPLES)
    print(f"  总 BMP 样本数: {len(bmp_dataset)}")

    val_size = int(len(bmp_dataset) * 0.15)
    train_size = len(bmp_dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        bmp_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(Config.SEED),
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
    print(f"  训练: {train_size}, 验证: {val_size}")

    # 模型
    print("\n[2/5] 正在创建扩散模型...")
    encoder = ByteStreamEncoder(latent_dim=Config.DIFF_LATENT_DIM)
    unet = UNetDenoiser(cond_dim=Config.DIFF_LATENT_DIM)
    scheduler = NoiseScheduler(T=Config.DIFF_T)
    model = DiffusionReconstructor(
        unet=unet,
        encoder=encoder,
        scheduler=scheduler,
    ).to(Config.DEVICE)
    print(f"  总参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  UNet 参数量: {sum(p.numel() for p in unet.parameters()):,}")

    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)

    # 训练
    print("\n[3/5] 正在训练...")
    best_val_l1 = float('inf')

    for epoch in range(1, Config.EPOCHS_DIFFUSION + 1):
        print(f"\n{'─' * 50}")
        print(f"  Epoch {epoch}/{Config.EPOCHS_DIFFUSION}")

        loss = train_one_epoch(
            model, train_loader, optimizer, Config.DEVICE, epoch, writer,
        )

        val_l1, val_psnr, viz_samples = validate(
            model, val_loader, Config.DEVICE, epoch, writer,
            num_sample_steps=Config.DIFF_SAMPLE_STEPS,
        )

        print(f"  训练 loss: {loss:.6f}")
        print(f"  验证 L1: {val_l1:.4f} | PSNR: {val_psnr:.2f} dB")

        # 可视化
        if epoch % 10 == 0 or epoch == 1 or epoch == Config.EPOCHS_DIFFUSION:
            viz_path = os.path.join(Config.SAMPLE_INFERENCE_DIR,
                                    f'diffusion_epoch_{epoch}.png')
            visualize_reconstruction(viz_samples, viz_path, epoch)
            print(f"  可视化: {viz_path}")

        # 保存最佳模型
        if val_l1 < best_val_l1:
            best_val_l1 = val_l1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'unet_state_dict': unet.state_dict(),
                'encoder_state_dict': encoder.state_dict(),
                'optimizer': optimizer.state_dict(),
                'val_l1': val_l1,
                'val_psnr': val_psnr,
            }, Config.DIFF_CKPT)
            print(f"  ✓ 模型已保存 (最佳 val_l1: {best_val_l1:.4f})")

    writer.close()
    print(f"\n{'=' * 60}")
    print(f"  扩散模型训练完成!")
    print(f"  最佳验证 L1: {best_val_l1:.4f}")
    print(f"  模型: {Config.DIFF_CKPT}")
    print(f"{'=' * 60}")

    return best_val_l1


if __name__ == '__main__':
    main()

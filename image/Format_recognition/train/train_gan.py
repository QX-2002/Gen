"""
GAN 图像重建器的训练脚本。

交替训练判别器（D）和生成器（G），
Generator loss = λ₁·L1 + λ₂·BCE(adversarial)

用法:
    python train/train_gan.py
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
from models.gan import Generator, Discriminator


def filter_bmp_subset(dataset, max_samples=Config.NUM_SAMPLES):
    """仅保留 BMP 样本。"""
    fmt_idx = Config.FORMATS.index('bmp')
    n_formats = len(Config.FORMATS)
    bmp_indices = list(range(fmt_idx, len(dataset), n_formats))
    bmp_indices = bmp_indices[:max_samples]
    return Subset(dataset, bmp_indices)


def train_one_epoch(
    G, D,
    loader,
    optim_G, optim_D,
    criterion_gan,
    criterion_l1,
    device,
    epoch,
    writer,
    lambda_l1=Config.GAN_L1_LAMBDA,
):
    """
    训练一个 epoch，交替更新 D 和 G。
    """
    G.train()
    D.train()
    running_d_loss = 0.0
    running_g_loss = 0.0
    running_l1_loss = 0.0

    pbar = tqdm(loader, desc=f"GAN Epoch {epoch}")
    for batch_idx, (bytes_t, _, img_t) in enumerate(pbar):
        inputs = bytes_t.float().unsqueeze(1).to(device)  # (B, 1, S)
        real_imgs = img_t.to(device)                       # (B, C, H, W)

        B = inputs.size(0)
        real_labels = torch.full((B, 1), 0.9, device=device)  # 平滑标签
        fake_labels = torch.full((B, 1), 0.1, device=device)

        # ========== 训练判别器 ==========
        optim_D.zero_grad()

        # 真实图像
        real_pred = D(real_imgs)
        d_loss_real = criterion_gan(real_pred, real_labels)

        # 伪造图像
        fake_imgs = G(inputs)
        fake_pred = D(fake_imgs.detach())
        d_loss_fake = criterion_gan(fake_pred, fake_labels)

        d_loss = (d_loss_real + d_loss_fake) * 0.5
        d_loss.backward()
        optim_D.step()

        # ========== 训练生成器 ==========
        optim_G.zero_grad()

        fake_imgs = G(inputs)
        fake_pred = D(fake_imgs)
        g_adv_loss = criterion_gan(fake_pred, real_labels)
        g_l1_loss = criterion_l1(fake_imgs, real_imgs)
        g_loss = g_adv_loss + lambda_l1 * g_l1_loss

        g_loss.backward()
        optim_G.step()

        running_d_loss += d_loss.item()
        running_g_loss += g_loss.item()
        running_l1_loss += g_l1_loss.item()

        global_step = epoch * len(loader) + batch_idx
        writer.add_scalar('GAN/D_loss', d_loss.item(), global_step)
        writer.add_scalar('GAN/G_loss', g_loss.item(), global_step)
        writer.add_scalar('GAN/L1_loss', g_l1_loss.item(), global_step)

        pbar.set_postfix({
            'D': f'{d_loss.item():.4f}',
            'G': f'{g_loss.item():.4f}',
            'L1': f'{g_l1_loss.item():.4f}',
        })

    avg_d_loss = running_d_loss / len(loader)
    avg_g_loss = running_g_loss / len(loader)
    avg_l1 = running_l1_loss / len(loader)
    writer.add_scalar('GAN/Epoch_D_loss', avg_d_loss, epoch)
    writer.add_scalar('GAN/Epoch_G_loss', avg_g_loss, epoch)

    return avg_d_loss, avg_g_loss, avg_l1


@torch.no_grad()
def validate(G, loader, criterion_l1, device, epoch, writer):
    """验证生成器。"""
    G.eval()
    running_l1 = 0.0
    psnr_values = []
    viz_samples = []

    for batch_idx, (bytes_t, _, img_t) in enumerate(tqdm(loader, desc="验证")):
        inputs = bytes_t.float().unsqueeze(1).to(device)
        targets = img_t.to(device)

        outputs = G(inputs)

        # L1 损失
        l1 = criterion_l1(outputs, targets).item()
        running_l1 += l1

        # PSNR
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

    writer.add_scalar('GAN/Val_L1', avg_l1, epoch)
    writer.add_scalar('GAN/Val_PSNR', avg_psnr, epoch)

    for i, sample in enumerate(viz_samples):
        writer.add_image(f'GAN/Val_target_{i}', sample['target'], epoch)
        writer.add_image(f'GAN/Val_recon_{i}', sample['output'], epoch)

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
        axes[1, i].set_title('GAN 重建'); axes[1, i].axis('off')

    plt.suptitle(f'GAN 重建结果 — Epoch {epoch}')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    print("=" * 60)
    print("  GAN 图像重建器训练")
    print("=" * 60)
    print(f"  设备: {Config.DEVICE}")
    print(f"  数据集: {Config.DATASET_NAME}")
    print(f"  轮数: {Config.EPOCHS_GAN}")
    print(f"  G LR: {Config.GAN_LR_G}, D LR: {Config.GAN_LR_D}")
    print(f"  L1 Lambda: {Config.GAN_L1_LAMBDA}")
    print("=" * 60)

    os.makedirs(Config.GAN_CKPT_DIR, exist_ok=True)
    os.makedirs(Config.SAMPLE_INFERENCE_DIR, exist_ok=True)
    log_dir = os.path.join(Config.LOG_DIR, 'gan')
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
    print(f"  训练: {train_size}, 验证: {val_size}")

    # 模型
    print("\n[2/5] 正在创建 GAN 模型...")
    G = Generator().to(Config.DEVICE)
    D = Discriminator().to(Config.DEVICE)
    print(f"  Generator 参数量: {sum(p.numel() for p in G.parameters()):,}")
    print(f"  Discriminator 参数量: {sum(p.numel() for p in D.parameters()):,}")

    # 损失和优化器
    criterion_gan = nn.BCEWithLogitsLoss()
    criterion_l1 = nn.L1Loss()
    optim_G = optim.Adam(G.parameters(), lr=Config.GAN_LR_G, betas=(0.5, 0.999))
    optim_D = optim.Adam(D.parameters(), lr=Config.GAN_LR_D, betas=(0.5, 0.999))

    # 训练
    print("\n[3/5] 正在训练...")
    best_val_l1 = float('inf')

    for epoch in range(1, Config.EPOCHS_GAN + 1):
        print(f"\n{'─' * 50}")
        print(f"  Epoch {epoch}/{Config.EPOCHS_GAN}")

        d_loss, g_loss, l1_train = train_one_epoch(
            G, D, train_loader, optim_G, optim_D,
            criterion_gan, criterion_l1, Config.DEVICE, epoch, writer,
        )

        val_l1, val_psnr, viz_samples = validate(
            G, val_loader, criterion_l1, Config.DEVICE, epoch, writer,
        )

        print(f"  D Loss: {d_loss:.4f} | G Loss: {g_loss:.4f} | L1: {l1_train:.4f}")
        print(f"  验证 L1: {val_l1:.4f} | PSNR: {val_psnr:.2f} dB")

        # 可视化
        if epoch % 10 == 0 or epoch == 1 or epoch == Config.EPOCHS_GAN:
            viz_path = os.path.join(Config.SAMPLE_INFERENCE_DIR, f'gan_epoch_{epoch}.png')
            visualize_reconstruction(viz_samples, viz_path, epoch)
            print(f"  可视化: {viz_path}")

        # 保存最佳模型
        if val_l1 < best_val_l1:
            best_val_l1 = val_l1
            torch.save({
                'epoch': epoch,
                'G_state_dict': G.state_dict(),
                'D_state_dict': D.state_dict(),
                'optim_G': optim_G.state_dict(),
                'optim_D': optim_D.state_dict(),
                'val_psnr': val_psnr,
                'val_l1': val_l1,
            }, Config.GAN_CKPT)
            print(f"  ✓ 模型已保存 (最佳 val_l1: {best_val_l1:.4f})")

    writer.close()
    print(f"\n{'=' * 60}")
    print(f"  GAN 训练完成!")
    print(f"  最佳验证 L1: {best_val_l1:.4f}")
    print(f"  模型: {Config.GAN_CKPT}")
    print(f"{'=' * 60}")

    return best_val_l1


if __name__ == '__main__':
    main()

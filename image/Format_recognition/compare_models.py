"""
三模型重建效果对比脚本。

加载训练好的 BMPReconstructor、GAN、Diffusion 模型，
在相同的测试样本上运行并排对比，输出:
  - 并排可视化网格图
  - PSNR / SSIM 数值表格

用法:
    python compare_models.py
    （或） python main.py --mode compare
"""

import os
import sys
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(__file__))

from config import Config
from data.dataset import BinaryStreamDataset, collate_binary_streams


def compute_ssim(img1, img2, data_range=1.0):
    """
    计算 SSIM（结构相似性）。
    简化的逐通道实现。
    """
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
        img2 = img2.unsqueeze(0)

    B, C, H, W = img1.shape
    device = img1.device

    # 高斯权重
    gaussian_kernel = _gaussian_kernel(11, 1.5, device)
    gaussian_kernel = gaussian_kernel.view(1, 1, 11, 11).repeat(C, 1, 1, 1)

    # 均值
    mu1 = F.conv2d(img1, gaussian_kernel, padding=5, groups=C)
    mu2 = F.conv2d(img2, gaussian_kernel, padding=5, groups=C)

    sigma1_sq = F.conv2d(img1 ** 2, gaussian_kernel, padding=5, groups=C) - mu1 ** 2
    sigma2_sq = F.conv2d(img2 ** 2, gaussian_kernel, padding=5, groups=C) - mu2 ** 2
    sigma12 = F.conv2d(img1 * img2, gaussian_kernel, padding=5, groups=C) - mu1 * mu2

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim_map.mean().item()


def _gaussian_kernel(size, sigma, device):
    """生成高斯核。"""
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    kernel = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    return kernel


def load_model(model_type, device):
    """
    加载指定类型的模型。

    参数:
        model_type: 'bmp', 'gan', 'diffusion'

    返回:
        model 或 None（如果检查点不存在）
    """
    if model_type == 'bmp':
        from models.reconstructor import BMPReconstructor
        ckpt_path = Config.RECONSTRUCTOR_CKPT_BMP
        if not os.path.exists(ckpt_path):
            return None
        model = BMPReconstructor().to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        return model

    elif model_type == 'gan':
        from models.gan import Generator
        ckpt_path = Config.GAN_CKPT
        if not os.path.exists(ckpt_path):
            return None
        model = Generator().to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['G_state_dict'])
        model.eval()
        return model

    elif model_type == 'diffusion':
        from models.diffusion import DiffusionReconstructor
        ckpt_path = Config.DIFF_CKPT
        if not os.path.exists(ckpt_path):
            return None
        model = DiffusionReconstructor().to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()
        return model

    return None


def filter_bmp_subset(dataset, max_samples=None):
    """仅保留 BMP 样本。"""
    fmt_idx = Config.FORMATS.index('bmp')
    n_formats = len(Config.FORMATS)
    bmp_indices = list(range(fmt_idx, len(dataset), n_formats))
    if max_samples:
        bmp_indices = bmp_indices[:max_samples]
    return Subset(dataset, bmp_indices)


@torch.no_grad()
def evaluate_model(model, model_name, loader, device, num_samples=None):
    """
    在数据加载器上评估模型。

    返回:
        metrics dict: {'psnr': float, 'ssim': float, 'l1': float}
        以及样本列表用于可视化
    """
    model.eval()
    psnr_list = []
    ssim_list = []
    l1_list = []
    samples = []

    for batch_idx, (bytes_t, _, img_t) in enumerate(tqdm(loader, desc=f"评估 {model_name}")):
        inputs = bytes_t.float().unsqueeze(1).to(device)
        targets = img_t.to(device)

        if model_name == 'diffusion':
            outputs = model.sample(inputs, num_steps=Config.DIFF_SAMPLE_STEPS,
                                   method='ddim')
        else:
            outputs = model(inputs)

        outputs = torch.clamp(outputs, 0, 1)

        # 指标
        l1 = F.l1_loss(outputs, targets).item()
        mse = F.mse_loss(outputs, targets).item()
        psnr = 10 * np.log10(1.0 / mse) if mse > 0 else 100.0

        l1_list.append(l1)
        psnr_list.append(psnr)

        # SSIM（逐样本）
        for i in range(targets.size(0)):
            ssim = compute_ssim(
                outputs[i].unsqueeze(0), targets[i].unsqueeze(0)
            )
            ssim_list.append(ssim)

        # 收集前 8 个样本用于可视化
        if len(samples) < 8:
            for i in range(min(8 - len(samples), targets.size(0))):
                samples.append({
                    'bytes': bytes_t[i],
                    'original': img_t[i].cpu(),
                    'recon': outputs[i].cpu(),
                })

        if num_samples and batch_idx * Config.BATCH_SIZE >= num_samples:
            break

    metrics = {
        'psnr': np.mean(psnr_list) if psnr_list else 0,
        'ssim': np.mean(ssim_list) if ssim_list else 0,
        'l1': np.mean(l1_list) if l1_list else 0,
    }
    return metrics, samples


def main():
    print("=" * 60)
    print("  三模型重建方法对比")
    print("=" * 60)
    print(f"  设备: {Config.DEVICE}")
    print(f"  数据集: {Config.DATASET_NAME}")
    print("=" * 60)

    os.makedirs(Config.COMPARISON_DIR, exist_ok=True)

    # 加载三个模型
    print("\n[1/4] 正在加载模型...")
    models = {}
    for name in ['bmp', 'gan', 'diffusion']:
        model = load_model(name, Config.DEVICE)
        if model is not None:
            models[name] = model
            param_count = sum(p.numel() for p in model.parameters())
            print(f"  ✓ {name}: 已加载 ({param_count:,} 参数)")
        else:
            print(f"  ✗ {name}: 未找到检查点，跳过")

    if not models:
        print("  ❌ 没有找到任何已训练的模型！")
        print("  请先运行训练脚本:")
        print("    python main.py --mode train_reconstructor")
        print("    python main.py --mode train_gan")
        print("    python main.py --mode train_diffusion")
        return

    # 准备测试数据
    print("\n[2/4] 正在加载测试数据...")
    test_dataset = BinaryStreamDataset(
        train=False,
        num_samples_per_format=100,
    )
    bmp_test = filter_bmp_subset(test_dataset, max_samples=50)
    test_loader = DataLoader(
        bmp_test, batch_size=Config.BATCH_SIZE,
        shuffle=False, collate_fn=collate_binary_streams,
        num_workers=Config.NUM_WORKERS,
    )
    print(f"  测试样本数: {len(bmp_test)}")

    # 评估
    print("\n[3/4] 正在评估...")
    all_metrics = {}
    all_samples = {}
    for name, model in models.items():
        metrics, samples = evaluate_model(model, name, test_loader, Config.DEVICE)
        all_metrics[name] = metrics
        all_samples[name] = samples

    # 打印数值对比
    print(f"\n{'=' * 60}")
    print(f"  {'模型':<20} {'PSNR ↑':<15} {'SSIM ↑':<15} {'L1 ↓':<15}")
    print(f"  {'-'*55}")
    for name in ['bmp', 'gan', 'diffusion']:
        if name in all_metrics:
            m = all_metrics[name]
            label = {'bmp': 'BMPReconstructor (AE)',
                     'gan': 'GAN',
                     'diffusion': 'Diffusion (DDPM)'}[name]
            print(f"  {label:<20} {m['psnr']:<15.2f} {m['ssim']:<15.4f} {m['l1']:<15.6f}")
    print(f"{'=' * 60}")

    # 生成对比图
    print("\n[4/4] 正在生成对比可视化...")
    available_names = [n for n in ['bmp', 'gan', 'diffusion'] if n in models]
    n_models = len(available_names)

    for sample_idx in range(min(8, len(all_samples[available_names[0]]))):
        fig, axes = plt.subplots(1, n_models + 1, figsize=((n_models + 1) * 3, 3.5))

        # 原始图像
        sample = all_samples[available_names[0]][sample_idx]
        orig = torch.clamp(sample['original'], 0, 1)
        if orig.shape[0] == 1:
            axes[0].imshow(orig.squeeze(0).numpy(), cmap='gray')
        else:
            axes[0].imshow(orig.permute(1, 2, 0).numpy())
        axes[0].set_title('原始', fontsize=12)
        axes[0].axis('off')

        # 各模型重建
        for i, name in enumerate(available_names):
            recon = torch.clamp(all_samples[name][sample_idx]['recon'], 0, 1)
            if recon.shape[0] == 1:
                axes[i + 1].imshow(recon.squeeze(0).numpy(), cmap='gray')
            else:
                axes[i + 1].imshow(recon.permute(1, 2, 0).numpy())

            label = {'bmp': 'AE',
                     'gan': 'GAN',
                     'diffusion': 'Diff'}[name]
            m = all_metrics[name]
            axes[i + 1].set_title(f'{label}\nPSNR: {m["psnr"]:.1f}\nSSIM: {m["ssim"]:.3f}',
                                  fontsize=9)
            axes[i + 1].axis('off')

        plt.tight_layout()
        save_path = os.path.join(Config.COMPARISON_DIR, f'compare_sample_{sample_idx}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    # 生成汇总网格（8 个样本 x N+1 列）
    fig, axes = plt.subplots(8, n_models + 1,
                             figsize=((n_models + 1) * 3, 8 * 3))
    col_labels = ['原始'] + [{'bmp': 'AE', 'gan': 'GAN', 'diffusion': 'Diff'}[n]
                             for n in available_names]

    for row in range(8):
        sample = all_samples[available_names[0]][row] if row < len(all_samples[available_names[0]]) else None
        if sample is None:
            continue

        # 原始
        orig = torch.clamp(sample['original'], 0, 1)
        if orig.shape[0] == 1:
            axes[row, 0].imshow(orig.squeeze(0).numpy(), cmap='gray')
        else:
            axes[row, 0].imshow(orig.permute(1, 2, 0).numpy())
        axes[row, 0].set_title(f'原始', fontsize=10)
        axes[row, 0].axis('off')

        # 各模型
        for i, name in enumerate(available_names):
            if row < len(all_samples[name]):
                recon = torch.clamp(all_samples[name][row]['recon'], 0, 1)
                if recon.shape[0] == 1:
                    axes[row, i + 1].imshow(recon.squeeze(0).numpy(), cmap='gray')
                else:
                    axes[row, i + 1].imshow(recon.permute(1, 2, 0).numpy())
                m = all_metrics[name]
                axes[row, i + 1].set_title(
                    f'{col_labels[i+1]}\n{m["psnr"]:.1f}dB / {m["ssim"]:.3f}',
                    fontsize=8
                )
            axes[row, i + 1].axis('off')

    plt.tight_layout()
    grid_path = os.path.join(Config.COMPARISON_DIR, 'comparison_grid.png')
    plt.savefig(grid_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  汇总对比图: {grid_path}")
    print(f"  单样本对比: {Config.COMPARISON_DIR}/compare_sample_*.png")

    # 保存指标到文件
    metrics_path = os.path.join(Config.COMPARISON_DIR, 'metrics.txt')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write("三模型重建对比结果\n")
        f.write("=" * 60 + "\n")
        f.write(f"{'模型':<20} {'PSNR ↑':<15} {'SSIM ↑':<15} {'L1 ↓':<15}\n")
        f.write("-" * 55 + "\n")
        for name in ['bmp', 'gan', 'diffusion']:
            if name in all_metrics:
                m = all_metrics[name]
                label = {'bmp': 'BMPReconstructor (AE)',
                         'gan': 'GAN',
                         'diffusion': 'Diffusion (DDPM)'}[name]
                f.write(f"{label:<20} {m['psnr']:<15.2f} {m['ssim']:<15.4f} {m['l1']:<15.6f}\n")
        f.write("=" * 60 + "\n")
        f.write(f"\n评估配置:\n")
        f.write(f"  数据集: {Config.DATASET_NAME}\n")
        f.write(f"  图像尺寸: {Config.IMG_SIZE}x{Config.IMG_SIZE}\n")
        f.write(f"  测试样本数: {len(bmp_test)}\n")
        f.write(f"  扩散采样步数: {Config.DIFF_SAMPLE_STEPS} (DDIM)\n")
        f.write(f"  设备: {Config.DEVICE}\n")
    print(f"  指标文件: {metrics_path}")

    print(f"\n{'=' * 60}")
    print(f"  对比完成!")
    print(f"  结果保存在: {Config.COMPARISON_DIR}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()

"""
评估脚本 — 在测试数据上运行完整流程并可视化结果。

本脚本：
1. 加载训练好的分类器和重建器
2. 在测试样本上运行推理
3. 计算指标（准确率、PSNR、SSIM）
4. 可视化成功和失败的重建结果

用法：
    python evaluate.py [--classifier_ckpt PATH] [--reconstructor_ckpt PATH]
"""

import os
import sys
import argparse
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))

from config import Config
from data.dataset import BinaryStreamDataset, collate_binary_streams
from models.classifier import FormatClassifier
from models.reconstructor import BMPReconstructor, GuidedReconstructor
from utils.binary_utils import format_from_bytes


def compute_psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """计算峰值信噪比（PSNR）。"""
    mse = F.mse_loss(img1, img2).item()
    if mse == 0:
        return 100.0
    return 10 * np.log10(1.0 / mse)


def compute_ssim(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """
    简化版结构相似性指数（SSIM）。
    在归一化图像上按通道计算。
    """
    # 简化的近似方法：对块计算平均结构相似性
    # 完整的 SSIM 会使用高斯滤波器；这里使用像素级代理指标
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
        img2 = img2.unsqueeze(0)

    batch_ssim = []
    for b in range(img1.size(0)):
        ch_ssim = []
        for c in range(img1.size(1)):
            x = img1[b, c]
            y = img2[b, c]

            mu_x = x.mean()
            mu_y = y.mean()
            sigma_x = x.std()
            sigma_y = y.std()
            sigma_xy = ((x - mu_x) * (y - mu_y)).mean()

            c1 = 0.01 ** 2
            c2 = 0.03 ** 2

            ssim_val = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
            ssim_val /= (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x ** 2 + sigma_y ** 2 + c2)
            ch_ssim.append(ssim_val.item())

        batch_ssim.append(np.mean(ch_ssim))

    return np.mean(batch_ssim)


@torch.no_grad()
def evaluate_classifier(model, test_loader, device):
    """在测试集上评估分类器。"""
    model.eval()
    correct = 0
    total = 0
    class_correct = [0] * Config.NUM_CLASSES
    class_total = [0] * Config.NUM_CLASSES

    for bytes_t, labels, _ in tqdm(test_loader, desc="正在评估分类器"):
        bytes_t = bytes_t.to(device)
        labels = labels.to(device)

        outputs = model(bytes_t)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        for i in range(labels.size(0)):
            label = labels[i].item()
            pred = predicted[i].item()
            class_total[label] += 1
            if pred == label:
                class_correct[label] += 1

    accuracy = 100. * correct / total
    results = {'overall_accuracy': accuracy}
    for i, fmt in enumerate(Config.FORMATS):
        acc = 100. * class_correct[i] / max(class_total[i], 1)
        results[f'{fmt}_accuracy'] = acc
        results[f'{fmt}_count'] = class_total[i]

    return results


@torch.no_grad()
def evaluate_reconstructor(model, test_loader_bmp, device):
    """在测试集上评估 BMP 重建器。"""
    model.eval()
    total_loss = 0.0
    psnr_values = []
    ssim_values = []
    n_samples = 0

    for bytes_t, _, img_t in tqdm(test_loader_bmp, desc="正在评估重建器"):
        inputs = bytes_t.float().unsqueeze(1).to(device)
        targets = img_t.to(device)

        outputs = model(inputs)
        loss = F.mse_loss(outputs, targets)

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        n_samples += batch_size

        for i in range(batch_size):
            psnr_values.append(compute_psnr(outputs[i], targets[i]))
            ssim_values.append(compute_ssim(outputs[i].cpu(), targets[i].cpu()))

    avg_loss = total_loss / n_samples
    avg_psnr = np.mean(psnr_values)
    avg_ssim = np.mean(ssim_values)

    return {
        'mse': avg_loss,
        'psnr': avg_psnr,
        'ssim': avg_ssim,
    }


def visualize_inference(
    classifier, reconstructor, test_dataset, device, save_dir, num_samples=8
):
    """在随机样本上运行完整流程并可视化结果。"""
    os.makedirs(save_dir, exist_ok=True)
    classifier.eval()
    if reconstructor is not None:
        reconstructor.eval()

    # 选择随机样本
    indices = np.random.choice(len(test_dataset), num_samples, replace=False)

    fig, axes = plt.subplots(4, num_samples, figsize=(num_samples * 2.5, 10))

    for col, idx in enumerate(indices):
        bytes_t, label, img_t = test_dataset[idx]
        format_true = Config.FORMATS[label.item()]

        # 分类器预测
        with torch.no_grad():
            logits = classifier(bytes_t.unsqueeze(0).to(device))
            probs = F.softmax(logits, dim=-1).squeeze(0)
            pred_idx = torch.argmax(probs).item()
            format_pred = Config.FORMATS[pred_idx]
            confidence = probs[pred_idx].item()

        # 重建
        recon_img = None
        if reconstructor is not None and format_pred == 'bmp':
            with torch.no_grad():
                recon_tensor = reconstructor.reconstruct(bytes_t.to(device))
            recon_img = recon_tensor.cpu()

        # 第 0 行：原始图像
        img_display = img_t
        if img_display.shape[0] == 1:
            axes[0, col].imshow(img_display.squeeze(0), cmap='gray')
        else:
            axes[0, col].imshow(img_display.permute(1, 2, 0))
        axes[0, col].set_title(f'原始图像\n({format_true})')
        axes[0, col].axis('off')

        # 第 1 行：字节流（前 200 字节）
        bytes_np = bytes_t[:200].numpy()
        axes[1, col].imshow(bytes_np.reshape(1, -1), aspect='auto', cmap='viridis')
        axes[1, col].set_title('前 200 字节')
        axes[1, col].set_yticks([])

        # 第 2 行：格式预测
        bar_colors = ['#ff9999', '#99ff99', '#9999ff']
        axes[2, col].bar(
            Config.FORMATS,
            probs.cpu().numpy(),
            color=bar_colors
        )
        axes[2, col].set_ylim(0, 1)
        axes[2, col].set_title(f'预测：{format_pred}\n({confidence:.1%})')
        axes[2, col].tick_params(axis='x', rotation=45)

        # 第 3 行：重建结果
        if recon_img is not None:
            if recon_img.shape[0] == 1:
                axes[3, col].imshow(recon_img.squeeze(0), cmap='gray')
            else:
                axes[3, col].imshow(recon_img.permute(1, 2, 0).clamp(0, 1))
            axes[3, col].set_title('重建结果 (BMP)')
        else:
            # 使用 PIL 从原始字节解码显示图像
            try:
                from PIL import Image
                from io import BytesIO
                raw_bytes = bytes_t.numpy().astype(np.uint8).tobytes()
                pil_img = Image.open(BytesIO(raw_bytes))
                axes[3, col].imshow(pil_img)
                axes[3, col].set_title(f'解码 ({format_pred})')
            except Exception:
                axes[3, col].text(0.5, 0.5, '无', ha='center', va='center')
                axes[3, col].set_title('重建：无')

        axes[3, col].axis('off')

    plt.suptitle('二进制流识别与图像重建系统 — 推理样本',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'inference_grid.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"推理可视化结果已保存至：{save_path}")


def main():
    parser = argparse.ArgumentParser(description='评估完整流程')
    parser.add_argument('--classifier_ckpt', default=Config.CLASSIFIER_CKPT,
                        help='分类器检查点路径')
    parser.add_argument('--reconstructor_ckpt', default=Config.RECONSTRUCTOR_CKPT_BMP,
                        help='BMP 重建器检查点路径')
    args = parser.parse_args()

    device = Config.DEVICE
    print("=" * 60)
    print("  评估流程")
    print("=" * 60)
    print(f"  设备：{device}")

    # 加载模型
    print("\n[1/4] 正在加载模型...")

    classifier = FormatClassifier().to(device)
    if os.path.exists(args.classifier_ckpt):
        ckpt = torch.load(args.classifier_ckpt, map_location=device)
        classifier.load_state_dict(ckpt['model_state_dict'])
        val_acc = ckpt.get('val_acc', 'N/A')
        print(f"  分类器已加载：{args.classifier_ckpt} (val_acc={val_acc})")
    else:
        print(f"  警告：分类器检查点未找到：{args.classifier_ckpt}")
        print(f"  将使用未训练的模型（随机权重）")

    reconstructor = None
    if os.path.exists(args.reconstructor_ckpt):
        reconstructor = BMPReconstructor().to(device)
        ckpt = torch.load(args.reconstructor_ckpt, map_location=device)
        reconstructor.load_state_dict(ckpt['model_state_dict'])
        val_psnr = ckpt.get('val_psnr', 'N/A')
        print(f"  重建器已加载：{args.reconstructor_ckpt} (val_psnr={val_psnr})")
    else:
        print(f"  重建器检查点未找到：{args.reconstructor_ckpt}")
        print(f"  跳过重建评估")

    # 准备测试数据
    print("\n[2/4] 正在准备测试数据...")
    test_dataset = BinaryStreamDataset(
        train=False,
        num_samples_per_format=min(100, Config.NUM_SAMPLES),
    )
    test_loader = DataLoader(
        test_dataset, batch_size=Config.BATCH_SIZE,
        collate_fn=collate_binary_streams, shuffle=False,
    )
    print(f"  测试样本数：{len(test_dataset)}")

    # 评估分类器
    print("\n[3/4] 正在评估分类器...")
    cls_results = evaluate_classifier(classifier, test_loader, device)
    print(f"  总体准确率：{cls_results['overall_accuracy']:.2f}%")
    for fmt in Config.FORMATS:
        print(f"  {fmt}: {cls_results[f'{fmt}_accuracy']:.1f}% "
              f"({cls_results[f'{fmt}_count']} 个样本)")

    # 评估重建器（仅 BMP）
    if reconstructor is not None:
        print("\n[4/4] 正在评估 BMP 重建器...")
        bmp_indices = list(range(Config.FORMATS.index('bmp'), len(test_dataset), len(Config.FORMATS)))
        bmp_dataset = torch.utils.data.Subset(test_dataset, bmp_indices[:100])
        bmp_loader = DataLoader(
            bmp_dataset, batch_size=Config.BATCH_SIZE,
            collate_fn=collate_binary_streams, shuffle=False,
        )
        recon_results = evaluate_reconstructor(reconstructor, bmp_loader, device)
        print(f"  MSE：{recon_results['mse']:.6f}")
        print(f"  PSNR：{recon_results['psnr']:.2f} dB")
        print(f"  SSIM：{recon_results['ssim']:.4f}")

    # 可视化
    print("\n  正在生成推理可视化结果...")
    save_dir = os.path.join(Config.OUTPUT_DIR, 'evaluation')
    visualize_inference(
        classifier, reconstructor, test_dataset, device,
        save_dir, num_samples=8,
    )

    print(f"\n{'=' * 60}")
    print(f"  评估完成！")
    print(f"  结果已保存至：{save_dir}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()

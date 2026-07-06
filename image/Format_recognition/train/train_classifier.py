"""
格式分类器（基于原始字节的 1D-CNN）的训练脚本。

本脚本：
1. 生成二进制流数据集
2. 训练 FormatClassifier
3. 验证并保存最佳模型
4. 输出分类指标

用法：
    python train/train_classifier.py
"""

import os
import sys
import time
import json
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

# 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import Config
from data.dataset import get_dataloaders, get_test_dataloader
from models.classifier import FormatClassifier


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
) -> float:
    """训练模型一个 epoch 并返回平均损失。"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"训练 Epoch {epoch}")
    for batch_idx, (bytes_t, labels, _) in enumerate(pbar):
        bytes_t = bytes_t.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(bytes_t)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # 准确率
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100. * correct / total:.2f}%'
        })

        # 记录每批结果
        global_step = epoch * len(loader) + batch_idx
        writer.add_scalar('Train/batch_loss', loss.item(), global_step)

    avg_loss = running_loss / len(loader)
    accuracy = 100. * correct / total
    writer.add_scalar('Train/epoch_loss', avg_loss, epoch)
    writer.add_scalar('Train/epoch_accuracy', accuracy, epoch)

    return avg_loss, accuracy


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
    tag: str = 'Val'
) -> tuple:
    """验证模型并返回 (loss, accuracy, per_class_accuracy)。"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    # 各类别指标
    class_correct = [0] * Config.NUM_CLASSES
    class_total = [0] * Config.NUM_CLASSES
    conf_matrix = np.zeros((Config.NUM_CLASSES, Config.NUM_CLASSES), dtype=int)

    for bytes_t, labels, _ in tqdm(loader, desc=f"{tag}"):
        bytes_t = bytes_t.to(device)
        labels = labels.to(device)

        outputs = model(bytes_t)
        loss = criterion(outputs, labels)

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # 各类别统计
        for i in range(labels.size(0)):
            label = labels[i].item()
            pred = predicted[i].item()
            class_total[label] += 1
            if pred == label:
                class_correct[label] += 1
            conf_matrix[label][pred] += 1

    avg_loss = running_loss / len(loader)
    accuracy = 100. * correct / total

    writer.add_scalar(f'{tag}/loss', avg_loss, epoch)
    writer.add_scalar(f'{tag}/accuracy', accuracy, epoch)

    # 各类别准确率
    per_class_acc = {}
    for i, fmt in enumerate(Config.FORMATS):
        acc = 100. * class_correct[i] / max(class_total[i], 1)
        per_class_acc[fmt] = {
            'accuracy': acc,
            'total': class_total[i],
            'correct': class_correct[i],
        }
        writer.add_scalar(f'{tag}/acc_{fmt}', acc, epoch)

    return avg_loss, accuracy, per_class_acc, conf_matrix


def main():
    """格式分类器的主训练循环。"""
    print("=" * 60)
    print("  二进制流格式分类器训练")
    print("=" * 60)
    print(f"  设备：{Config.DEVICE}")
    print(f"  数据集：{Config.DATASET_NAME}")
    print(f"  批大小：{Config.BATCH_SIZE}")
    print(f"  训练轮数：{Config.EPOCHS_CLASSIFIER}")
    print(f"  最大字节数：{Config.MAX_BYTES}")
    print(f"  格式：{Config.FORMATS}")
    print("=" * 60)

    # 创建输出目录
    os.makedirs(os.path.dirname(Config.CLASSIFIER_CKPT), exist_ok=True)
    log_dir = os.path.join(Config.LOG_DIR, 'classifier')
    writer = SummaryWriter(log_dir)

    # 设置随机种子
    torch.manual_seed(Config.SEED)
    np.random.seed(Config.SEED)

    # 准备数据集
    print("\n[1/4] 正在生成数据集...")
    train_loader, val_loader = get_dataloaders(
        batch_size=Config.BATCH_SIZE,
        num_samples_per_format=Config.NUM_SAMPLES,
    )

    # 创建模型
    print("\n[2/4] 正在创建模型...")
    model = FormatClassifier().to(Config.DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  总参数量：{total_params:,}")

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5,
    )

    # 训练循环
    print("\n[3/4] 正在训练...")
    best_val_acc = 0.0
    train_losses = []
    val_losses = []
    val_accuracies = []

    for epoch in range(1, Config.EPOCHS_CLASSIFIER + 1):
        print(f"\n{'─' * 50}")
        print(f"  Epoch {epoch}/{Config.EPOCHS_CLASSIFIER}")

        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer,
            Config.DEVICE, epoch, writer
        )
        train_losses.append(train_loss)

        # 验证
        val_loss, val_acc, per_class, conf_mat = validate(
            model, val_loader, criterion, Config.DEVICE, epoch, writer
        )
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        print(f"  训练损失：{train_loss:.4f} | 训练准确率：{train_acc:.2f}%")
        print(f"  验证损失：{val_loss:.4f} | 验证准确率：{val_acc:.2f}%")

        # 各类别准确率
        for fmt, metrics in per_class.items():
            print(f"    {fmt}: {metrics['accuracy']:.1f}% ({metrics['correct']}/{metrics['total']})")

        # 混淆矩阵
        print(f"  混淆矩阵：")
        print(f"    {'':>8} {Config.FORMATS[0]:>8} {Config.FORMATS[1]:>8} {Config.FORMATS[2]:>8}")
        for i, fmt in enumerate(Config.FORMATS):
            print(f"    {fmt:>8} {conf_mat[i][0]:>8} {conf_mat[i][1]:>8} {conf_mat[i][2]:>8}")

        # 调整学习率
        scheduler.step(val_loss)

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'config': {
                    'model': 'FormatClassifier',
                    'embed_dim': Config.EMBED_DIM,
                    'num_classes': Config.NUM_CLASSES,
                }
            }, Config.CLASSIFIER_CKPT)
            print(f"  ✓ 模型已保存（最佳验证准确率：{best_val_acc:.2f}%）")

    # 最终评估
    print("\n[4/4] 在测试集上进行最终评估...")
    try:
        test_loader = get_test_dataloader(batch_size=Config.BATCH_SIZE)

        # 加载最佳模型
        checkpoint = torch.load(Config.CLASSIFIER_CKPT, map_location=Config.DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])

        test_loss, test_acc, test_per_class, test_conf_mat = validate(
            model, test_loader, criterion, Config.DEVICE,
            epoch=Config.EPOCHS_CLASSIFIER + 1,
            writer=writer,
            tag='Test'
        )

        print(f"\n  测试结果：")
        print(f"  损失：{test_loss:.4f} | 准确率：{test_acc:.2f}%")
        for fmt, metrics in test_per_class.items():
            print(f"    {fmt}: {metrics['accuracy']:.1f}% ({metrics['correct']}/{metrics['total']})")

        print(f"\n  测试混淆矩阵：")
        print(f"    {'':>8} {Config.FORMATS[0]:>8} {Config.FORMATS[1]:>8} {Config.FORMATS[2]:>8}")
        for i, fmt in enumerate(Config.FORMATS):
            print(f"    {fmt:>8} {test_conf_mat[i][0]:>8} {test_conf_mat[i][1]:>8} {test_conf_mat[i][2]:>8}")

    except Exception as e:
        print(f"  测试评估已跳过：{e}")
        # 创建测试加载器而不下载 CIFAR-10 测试集
        print("  （测试集需单独下载，此处使用验证集结果）")

    writer.close()
    print(f"\n{'=' * 60}")
    print(f"  训练完成！最佳验证准确率：{best_val_acc:.2f}%")
    print(f"  模型保存至：{Config.CLASSIFIER_CKPT}")
    print(f"  TensorBoard 日志：{log_dir}")
    print(f"{'=' * 60}")

    return best_val_acc


if __name__ == '__main__':
    main()

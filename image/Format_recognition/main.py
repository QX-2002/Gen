"""
===========================================================
  二进制流识别与图像重建系统
===========================================================

一个深度学习系统，实现：
1. 从原始二进制字节识别图像格式（JPEG/PNG/BMP）
2. 从原始字节重建图像

架构：
  - FormatClassifier：基于字节嵌入的 1D-CNN（受 MalConv 启发）
  - BMPReconstructor：从 BMP 字节到 RGB 图像的自编码器
  - GuidedReconstructor：混合深度学习 + 标准库方法

用法：
    python main.py --mode train_classifier
    python main.py --mode train_reconstructor
    python main.py --mode evaluate
    python main.py --mode infer --file <path>
    python main.py --mode demo          # 使用生成的数据快速演示
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image
from io import BytesIO

# 添加项目根目录
sys.path.insert(0, os.path.dirname(__file__))

from config import Config
from utils.binary_utils import read_raw_bytes, format_from_bytes, \
    bytes_to_numpy, compute_byte_statistics


def check_dependencies():
    """检查所有必需的包是否已安装。"""
    missing = []
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")
    except ImportError:
        missing.append('torch')

    try:
        import torchvision
        print(f"  ✓ torchvision {torchvision.__version__}")
    except ImportError:
        missing.append('torchvision')

    try:
        from PIL import Image
        print(f"  ✓ Pillow {Image.__version__}")
    except ImportError:
        missing.append('Pillow')

    try:
        import numpy as np
        print(f"  ✓ NumPy {np.__version__}")
    except ImportError:
        missing.append('numpy')

    return missing


def train_classifier():
    """训练格式分类器。"""
    from train.train_classifier import main
    main()


def train_reconstructor():
    """训练 BMP 重建器。"""
    from train.train_reconstructor import main
    main()


def evaluate():
    """运行完整评估流程。"""
    from evaluate import main
    main()


def train_gan():
    """训练 GAN 图像重建器。"""
    from train.train_gan import main
    main()


def train_diffusion():
    """训练扩散模型图像重建器。"""
    from train.train_diffusion import main
    main()


def compare_models():
    """对比三种重建方法：BMPReconstructor vs GAN vs Diffusion。"""
    from compare_models import main
    main()


def infer_single_file(filepath: str):
    """
    对单个二进制文件运行完整推理流程。

    1. 读取原始字节
    2. 检测格式（分类器或启发式方法）
    3. 重建图像（深度学习模型或标准解码器）
    """
    import torch
    import torch.nn.functional as F

    print(f"\n  正在推理：{filepath}")
    print(f"  文件大小：{os.path.getsize(filepath)} 字节")

    # 读取原始字节
    raw_bytes = read_raw_bytes(filepath, max_len=Config.MAX_BYTES)
    bytes_arr = bytes_to_numpy(raw_bytes, Config.MAX_BYTES)
    bytes_tensor = torch.from_numpy(bytes_arr).long()

    # 计算字节统计信息
    stats = compute_byte_statistics(raw_bytes)
    print(f"  字节统计：均值={stats['mean']:.1f}, "
          f"标准差={stats['std']:.1f}, "
          f"信息熵={stats['entropy']:.2f}")

    # Magic 字节检测
    magic_format = format_from_bytes(raw_bytes)
    print(f"  Magic 字节指示的格式：{magic_format}")

    # 加载分类器（如果可用）
    device = Config.DEVICE
    classifier = None
    classifier_path = Config.CLASSIFIER_CKPT
    if os.path.exists(classifier_path):
        from models.classifier import FormatClassifier
        classifier = FormatClassifier().to(device)
        ckpt = torch.load(classifier_path, map_location=device)
        classifier.load_state_dict(ckpt['model_state_dict'])
        classifier.eval()

        with torch.no_grad():
            logits = classifier(bytes_tensor.unsqueeze(0).to(device))
            probs = F.softmax(logits, dim=-1).squeeze(0)
            pred_idx = torch.argmax(probs).item()
            pred_format = Config.FORMATS[pred_idx]
            confidence = probs[pred_idx].item()

        print(f"  深度学习分类器预测结果：{pred_format} "
              f"（置信度：{confidence:.2%})")
        print(f"  各类别概率：JPEG={probs[0]:.2%}, "
              f"PNG={probs[1]:.2%}, "
              f"BMP={probs[2]:.2%}")
    else:
        pred_format = magic_format if magic_format != 'unknown' else 'bmp'
        confidence = 1.0
        print(f"  未找到分类器，使用 Magic 字节检测结果：{pred_format}")

    # 尝试重建
    print(f"\n  正在从 {pred_format} 格式的字节重建图像...")

    if pred_format == 'bmp' and os.path.exists(Config.RECONSTRUCTOR_CKPT_BMP):
        # 使用深度学习重建器处理 BMP
        from models.reconstructor import BMPReconstructor
        reconstructor = BMPReconstructor().to(device)
        ckpt = torch.load(Config.RECONSTRUCTOR_CKPT_BMP, map_location=device)
        reconstructor.load_state_dict(ckpt['model_state_dict'])
        reconstructor.eval()

        with torch.no_grad():
            recon_tensor = reconstructor.reconstruct(bytes_tensor.to(device))

        result = {
            'format': 'bmp',
            'method': 'deep_learning_autoencoder',
            'tensor': recon_tensor.cpu(),
        }

        # 保存重建后的图像
        out_dir = os.path.join(Config.OUTPUT_DIR, 'inference_results')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f'reconstructed_{os.path.basename(filepath)}.png')

        # 将张量转换为 PIL 图像
        recon_img = recon_tensor.clamp(0, 1)
        if recon_img.shape[0] == 1:
            pil_img = Image.fromarray(
                (recon_img.squeeze(0).numpy() * 255).astype(np.uint8), 'L'
            )
        else:
            pil_img = Image.fromarray(
                (recon_img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            )
        pil_img.save(out_path)
        print(f"  ✓ 重建图像已保存：{out_path}")

    else:
        # 使用标准解码器处理 JPEG/PNG
        try:
            decoded_img = Image.open(BytesIO(raw_bytes))
            out_dir = os.path.join(Config.OUTPUT_DIR, 'inference_results')
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f'decoded_{os.path.basename(filepath)}.png')
            decoded_img.save(out_path)

            result = {
                'format': pred_format,
                'method': 'standard_decoder',
                'pil_image': decoded_img,
            }
            print(f"  ✓ 使用标准库解码完成：{out_path}")
            print(f"    图像尺寸：{decoded_img.size}")
        except Exception as e:
            result = {
                'format': pred_format,
                'method': 'failed',
                'error': str(e),
            }
            print(f"  ✗ 解码失败：{e}")

    return result


def run_demo():
    """运行完整的快速演示流程。"""
    print("\n  ===== 快速演示 =====")
    print("  正在生成样本数据并测试流程...")

    # 生成小型测试数据集
    print("\n  [步骤 1] 从 CIFAR-10 图片生成二进制流...")
    from data.dataset import BinaryStreamDataset
    dataset = BinaryStreamDataset(
        train=True,
        num_samples_per_format=5,
    )
    print(f"  已生成 {len(dataset)} 个样本")

    # 通过 Magic 字节测试格式识别
    print("\n  [步骤 2] 通过 Magic 字节进行格式识别...")
    from utils.binary_utils import format_from_bytes
    for i in range(3):
        bytes_t, label, _ = dataset[i * 3]  # JPEG, PNG, BMP
        raw_bytes = bytes_t.numpy().astype(np.uint8).tobytes()
        magic_fmt = format_from_bytes(raw_bytes)
        true_fmt = Config.FORMATS[label.item()]
        print(f"    样本 {i*3}：真实格式={true_fmt}，magic_bytes 检测={magic_fmt}，"
              f"前16字节={' '.join(f'{b:02X}' for b in bytes_t[:16].numpy())}")

    # 简要的字节统计对比
    print("\n  [步骤 3] 不同格式的字节统计对比...")
    from utils.binary_utils import compute_byte_statistics
    bytes_jpeg, _, _ = dataset[0]  # JPEG
    bytes_png, _, _ = dataset[1]   # PNG
    bytes_bmp, _, _ = dataset[2]   # BMP

    for fmt_name, bt in [('JPEG', bytes_jpeg), ('PNG', bytes_png), ('BMP', bytes_bmp)]:
        raw = bt.numpy().astype(np.uint8).tobytes()
        stats = compute_byte_statistics(raw)
        print(f"    {fmt_name}：长度={stats['length']}，"
              f"信息熵={stats['entropy']:.2f}，"
              f"均值={stats['mean']:.1f}，"
              f"前4字节={' '.join(f'{b:02X}' for b in bt[:4].numpy())}")

    print("\n  ===== 演示完成 =====")
    print(f"  运行 'python main.py --mode train_classifier' 训练分类器。")
    print(f"  运行 'python main.py --mode train_reconstructor' 训练重建器。")
    print(f"  运行 'python main.py --mode evaluate' 评估训练好的模型。")


def main():
    parser = argparse.ArgumentParser(
        description='二进制流识别与图像重建系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例：
  python main.py --mode train_classifier      # 训练格式分类器
  python main.py --mode train_reconstructor    # 训练 BMP 重建器
  python main.py --mode train_gan              # 训练 GAN 重建器
  python main.py --mode train_diffusion        # 训练扩散模型重建器
  python main.py --mode evaluate               # 评估分类器 + BMP 重建器
  python main.py --mode compare                # 对比所有重建方法
  python main.py --mode infer --file test.bmp  # 对单个文件进行推理
  python main.py --mode demo                   # 快速演示
        """
    )
    parser.add_argument(
        '--mode', type=str, default='demo',
        choices=['train_classifier', 'train_reconstructor',
                 'train_gan', 'train_diffusion',
                 'evaluate', 'compare', 'infer', 'demo'],
        help='操作模式'
    )
    parser.add_argument('--file', type=str, help='用于推理的二进制文件路径')
    parser.add_argument('--check', action='store_true', help='仅检查依赖项')

    args = parser.parse_args()

    # 打印横幅
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     二进制流识别与图像重建系统                          ║")
    print("║        深度学习文件雕刻系统                             ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"  PyTorch 设备：{Config.DEVICE}")
    print(f"  数据集：{Config.DATASET_NAME}")
    print(f"  图像尺寸：{Config.IMG_SIZE}x{Config.IMG_SIZE}")
    print(f"  格式列表：{Config.FORMATS}")
    print()

    # 检查依赖项
    if args.check or args.mode in ('train_classifier', 'train_reconstructor'):
        print("正在检查依赖项...")
        missing = check_dependencies()
        if missing:
            print(f"\n  缺少的包：{', '.join(missing)}")
            print(f"  请运行：pip install -r requirements.txt")
            return
        print("  所有依赖项检查通过！\n")

    # 路由到对应模式
    if args.mode == 'train_classifier':
        train_classifier()
    elif args.mode == 'train_reconstructor':
        train_reconstructor()
    elif args.mode == 'train_gan':
        train_gan()
    elif args.mode == 'train_diffusion':
        train_diffusion()
    elif args.mode == 'evaluate':
        evaluate()
    elif args.mode == 'compare':
        compare_models()
    elif args.mode == 'infer':
        if not args.file:
            print("错误：推理模式需要 --file 参数")
            print("用法：python main.py --mode infer --file <path_to_binary_file>")
            return
        if not os.path.exists(args.file):
            print(f"错误：文件未找到：{args.file}")
            return
        result = infer_single_file(args.file)
    elif args.mode == 'demo':
        run_demo()
    else:
        parser.print_help()


if __name__ == '__main__':
    main()

"""只读的 CIFAR-10 Python-batch 读取器。

直接从磁盘读取官方 CIFAR-10 python batch 文件（``dataset/cifar-10-batches-py``），
从不下载，也从不写入 ``dataset/``。

官方格式是 Python 2 pickle；我们用
``encoding="latin1"`` 打开，因此 Python 2 和 Python 3 写出的 batch
都能正确加载。每张图像 3072 bytes：前 1024 R、接着 1024 G、最后
1024 B（channel-first）。本阶段会读取 label，但**不**将其编码进 DNA
payload。
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

__all__ = [
    "CIFAR_DIR",
    "BATCH_NAMES",
    "load_batch",
    "load_image",
    "load_image_gray",
    "verify_dataset",
]

CIFAR_DIR = Path("dataset/cifar-10-batches-py")
BATCH_NAMES = ["data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4", "data_batch_5"]
TEST_BATCH = "test_batch"
NUM_CLASSES = 10
IMAGE_BYTES = 3072
IMAGE_SIZE = 32


def load_batch(batch_name: str, cifar_dir=None) -> Dict[str, object]:
    """加载一个 CIFAR-10 batch（``data_batch_N`` 或 ``test_batch``）。

    返回 dict，包含 ``data``（np.uint8，(N, 3072) channel-first）、
    ``labels``（list[int]）、``filenames``（list[str]）和 ``batch_label``。
    """
    root = Path(cifar_dir) if cifar_dir is not None else CIFAR_DIR
    path = root / batch_name
    if not path.is_file():
        raise FileNotFoundError(f"CIFAR-10 batch 不存在: {path}（请勿联网下载，数据应已在 dataset/ 中）")
    with open(path, "rb") as f:
        batch = pickle.load(f, encoding="latin1")
    data = np.asarray(batch["data"], dtype=np.uint8)
    if data.ndim != 2 or data.shape[1] != IMAGE_BYTES:
        raise ValueError(f"batch {batch_name}: data 形状异常 {data.shape}，期望 (N, {IMAGE_BYTES})")
    return {
        "batch_label": batch.get("batch_label", batch_name),
        "data": data,
        "labels": list(batch["labels"]),
        "filenames": list(batch.get("filenames", [])),
    }


def load_image(split: str, image_id: int, cifar_dir=None) -> np.ndarray:
    """返回一张 CIFAR-10 图像，格式为 ``uint8[32, 32, 3]``（row-major RGB）。

    Args:
        split: ``"train"``（使用 data_batch_1..5，image_id 是在*拼接后*训练集中
            的索引）或 ``"test"``（test_batch）。
        image_id: 该 split 内的样本索引。
    """
    root = Path(cifar_dir) if cifar_dir is not None else CIFAR_DIR
    if split == "train":
        batches = [load_batch(name, root) for name in BATCH_NAMES]
        sizes = [b["data"].shape[0] for b in batches]
        total = sum(sizes)
        if not (0 <= image_id < total):
            raise IndexError(f"train image_id {image_id} 越界 (0..{total-1})")
        for b, size in zip(batches, sizes):
            if image_id < size:
                flat = b["data"][image_id]
                break
            image_id -= size
    elif split == "test":
        b = load_batch(TEST_BATCH, root)
        if not (0 <= image_id < b["data"].shape[0]):
            raise IndexError(f"test image_id {image_id} 越界 (0..{b['data'].shape[0]-1})")
        flat = b["data"][image_id]
    else:
        raise ValueError(f"split 必须是 'train' 或 'test'，got {split!r}")

    # channel-first [R*1024, G*1024, B*1024] -> [32, 32, 3]
    rgb = np.empty((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    rgb[:, :, 0] = flat[0 : 1024].reshape(32, 32)
    rgb[:, :, 1] = flat[1024 : 2048].reshape(32, 32)
    rgb[:, :, 2] = flat[2048 : 3072].reshape(32, 32)
    return rgb


def load_image_gray(split: str, image_id: int, cifar_dir=None) -> np.ndarray:
    """便捷函数：返回确定性的灰度图 ``uint8[32,32]``。"""
    from dna_image.grayscale import rgb_to_gray

    return rgb_to_gray(load_image(split, image_id, cifar_dir))


def verify_dataset(cifar_dir=None) -> Dict[str, int]:
    """校验磁盘上的 CIFAR-10 数据集（数量/形状）。只读。"""
    root = Path(cifar_dir) if cifar_dir is not None else CIFAR_DIR
    train_total = 0
    for name in BATCH_NAMES:
        b = load_batch(name, root)
        train_total += b["data"].shape[0]
        if b["data"].shape[1] != IMAGE_BYTES:
            raise ValueError(f"{name} 每张图不是 {IMAGE_BYTES} bytes")
    test = load_batch(TEST_BATCH, root)
    if train_total != 50000:
        raise ValueError(f"train 图像数应为 50000，实际 {train_total}")
    if test["data"].shape[0] != 10000:
        raise ValueError(f"test 图像数应为 10000，实际 {test['data'].shape[0]}")
    if test["data"].shape[1] != IMAGE_BYTES:
        raise ValueError("test_batch 每张图不是 3072 bytes")
    return {"train": train_total, "test": test["data"].shape[0], "image_bytes": IMAGE_BYTES}

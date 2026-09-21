"""只读的 CIFAR-10 辅助工具，使用确定性的整数灰度。

本模块刻意独立于 :mod:`dna_image`。CIFAR 的 Python
batch 将每张图像存为 1024 个红色字节，后接绿色和蓝色字节。
不会执行下载或数据集修改。
"""
from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Dict

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
CIFAR_DIR = _REPO_ROOT / "dataset" / "cifar-10-batches-py"
BATCH_NAMES = tuple(f"data_batch_{i}" for i in range(1, 6))
TEST_BATCH = "test_batch"
IMAGE_SIZE = 32
IMAGE_BYTES = 3 * IMAGE_SIZE * IMAGE_SIZE


@lru_cache(maxsize=16)
def _load_batch_cached(path_str: str) -> Dict[str, object]:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"CIFAR batch not found: {path}")
    with path.open("rb") as fh:
        obj = pickle.load(fh, encoding="latin1")
    data = np.asarray(obj.get("data"), dtype=np.uint8)
    if data.ndim != 2 or data.shape[1] != IMAGE_BYTES:
        raise ValueError(f"batch data must have shape (N, {IMAGE_BYTES}), got {data.shape}")
    labels = list(obj.get("labels", obj.get("fine_labels", [])))
    if labels and len(labels) != len(data):
        raise ValueError("label count does not match image count")
    return {"batch_label": obj.get("batch_label", path.name), "data": data,
            "labels": [int(x) for x in labels], "filenames": list(obj.get("filenames", []))}


def load_batch(batch_name: str, cifar_dir: str | Path | None = None) -> Dict[str, object]:
    """加载一个官方 CIFAR Python batch（带缓存），不修改磁盘上的内容。"""
    root = Path(cifar_dir) if cifar_dir is not None else CIFAR_DIR
    return _load_batch_cached(str(root / str(batch_name)))


def _flat_to_rgb(flat: np.ndarray) -> np.ndarray:
    a = np.asarray(flat, dtype=np.uint8).reshape(-1)
    if a.size != IMAGE_BYTES:
        raise ValueError(f"an image must contain {IMAGE_BYTES} bytes")
    n = IMAGE_SIZE * IMAGE_SIZE
    out = np.empty((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    for channel in range(3):
        out[:, :, channel] = a[channel * n:(channel + 1) * n].reshape(IMAGE_SIZE, IMAGE_SIZE)
    return out


def load_image(split: str, image_id: int, cifar_dir: str | Path | None = None) -> np.ndarray:
    """以行优先的 ``uint8[32, 32, 3]`` RGB 返回一张图像。"""
    if isinstance(image_id, bool) or int(image_id) != image_id:
        raise TypeError("image_id must be an integer")
    idx = int(image_id)
    root = Path(cifar_dir) if cifar_dir is not None else CIFAR_DIR
    if split == "test":
        batch = load_batch(TEST_BATCH, root)
        if not 0 <= idx < len(batch["data"]):
            raise IndexError(f"test image_id out of range: {idx}")
        return _flat_to_rgb(batch["data"][idx])
    if split != "train":
        raise ValueError("split must be 'train' or 'test'")
    if idx < 0:
        raise IndexError("image_id must be non-negative")
    for name in BATCH_NAMES:
        batch = load_batch(name, root)
        if idx < len(batch["data"]):
            return _flat_to_rgb(batch["data"][idx])
        idx -= len(batch["data"])
    raise IndexError("train image_id out of range")


def rgb_to_gray(rgb: np.ndarray | bytes | bytearray, height: int = 32, width: int = 32) -> np.ndarray:
    """将 RGB 转换为字节精确的灰度：``(299R+587G+114B+500)//1000``。"""
    n = int(height) * int(width)
    if isinstance(rgb, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(bytes(rgb), dtype=np.uint8)
        if arr.size != 3 * n:
            raise ValueError(f"expected {3*n} RGB bytes, got {arr.size}")
        channels = (arr[:n], arr[n:2*n], arr[2*n:])
    else:
        arr = np.asarray(rgb)
        if arr.shape == (height, width, 3):
            channels = tuple(arr[:, :, i].reshape(-1) for i in range(3))
        elif arr.ndim == 1 and arr.size == 3 * n:
            channels = (arr[:n], arr[n:2*n], arr[2*n:])
        else:
            raise ValueError(f"expected ({height}, {width}, 3) RGB array or {3*n} bytes")
    r, g, b = (np.asarray(c, dtype=np.int64) for c in channels)
    return ((299 * r + 587 * g + 114 * b + 500) // 1000).astype(np.uint8).reshape(height, width)


def load_image_gray(split: str, image_id: int, cifar_dir: str | Path | None = None) -> np.ndarray:
    return rgb_to_gray(load_image(split, image_id, cifar_dir))


def verify_dataset(cifar_dir: str | Path | None = None) -> Dict[str, int]:
    root = Path(cifar_dir) if cifar_dir is not None else CIFAR_DIR
    train = sum(len(load_batch(name, root)["data"]) for name in BATCH_NAMES)
    test = len(load_batch(TEST_BATCH, root)["data"])
    if train != 50000 or test != 10000:
        raise ValueError(f"expected CIFAR-10 sizes train=50000,test=10000; got {train},{test}")
    return {"train": train, "test": test, "image_bytes": IMAGE_BYTES}


__all__ = ["CIFAR_DIR", "BATCH_NAMES", "TEST_BATCH", "IMAGE_SIZE", "IMAGE_BYTES",
           "load_batch", "load_image", "rgb_to_gray", "load_image_gray", "verify_dataset"]

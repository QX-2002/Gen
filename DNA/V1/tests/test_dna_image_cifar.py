"""CIFAR-10 读取 + 确定性灰度测试（spec §18 第 1-2 项）。"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from dna_image.cifar import (
    CIFAR_DIR,
    BATCH_NAMES,
    TEST_BATCH,
    load_batch,
    load_image,
    load_image_gray,
    verify_dataset,
)
from dna_image.grayscale import rgb_to_gray

pytestmark = pytest.mark.cifar


def test_cifar_counts_and_shapes():
    counts = verify_dataset()
    assert counts == {"train": 50000, "test": 10000, "image_bytes": 3072}


def test_channel_first_layout_restores_rgb():
    """CIFAR 以 [R*1024, G*1024, B*1024] 存储；load_image 必须还原为 [32,32,3]。"""
    img = load_image("test", 0)
    assert img.shape == (32, 32, 3)
    assert img.dtype == np.uint8
    with open(CIFAR_DIR / TEST_BATCH, "rb") as f:
        batch = pickle.load(f, encoding="latin1")
    flat = batch["data"][0]
    assert img[0, 0, 0] == flat[0]          # R 在最前
    assert img[0, 0, 1] == flat[1024]       # G 在 1024 之后
    assert img[0, 0, 2] == flat[2048]       # B 在 2048 之后
    assert img[5, 7, 0] == flat[5 * 32 + 7]
    assert img[5, 7, 1] == flat[1024 + 5 * 32 + 7]
    assert img[5, 7, 2] == flat[2048 + 5 * 32 + 7]


def test_train_image_ids_map_across_batches():
    img0 = load_image("train", 0)
    # 最后一张 train 图像 = 索引 49999 -> data_batch_5 的最后一张
    img_last = load_image("train", 49999)
    with open(CIFAR_DIR / BATCH_NAMES[-1], "rb") as f:
        b5 = pickle.load(f, encoding="latin1")
    assert img_last[31, 31, 0] == b5["data"][-1][31 * 32 + 31]
    assert img0.shape == (32, 32, 3)


def test_labels_readable():
    b = load_batch(TEST_BATCH)
    assert len(b["labels"]) == 10000
    assert all(isinstance(x, int) for x in b["labels"])


# ---------------------------------------------------------------------------
# 灰度 golden vectors
# ---------------------------------------------------------------------------

def test_grayscale_formula_exact():
    """固定整数公式：(299R+587G+114B+500)//1000，逐字节精确。"""
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255  # 纯红
    assert rgb_to_gray(rgb)[0, 0] == (299 * 255 + 500) // 1000  # 76
    rgb[:, :, 0] = 0
    rgb[:, :, 1] = 255  # 纯绿
    assert rgb_to_gray(rgb)[0, 0] == (587 * 255 + 500) // 1000  # 150
    rgb[:, :, 1] = 0
    rgb[:, :, 2] = 255  # 纯蓝
    assert rgb_to_gray(rgb)[0, 0] == (114 * 255 + 500) // 1000  # 29
    rgb[:, :, 2] = 255
    rgb[:, :, 0] = 255
    rgb[:, :, 1] = 255  # 白色
    assert rgb_to_gray(rgb)[0, 0] == 255
    rgb[:, :, 0] = 0
    rgb[:, :, 1] = 0
    rgb[:, :, 2] = 0   # 黑色
    assert rgb_to_gray(rgb)[0, 0] == 0


def test_grayscale_golden_vector_real_image():
    """真实 CIFAR test 图像 0 的 golden vector（独立计算）。"""
    gray = load_image_gray("test", 0)
    assert gray.shape == (32, 32)
    assert gray.dtype == np.uint8
    row = gray.reshape(-1)
    assert row[0] == 119          # 像素 (0,0)：rgb(158,112,49) -> 119
    assert row[:8].tolist() == [119, 118, 123, 125, 119, 115, 121, 119]
    assert row[-8:].tolist() == [101, 123, 138, 126, 89, 67, 74, 58]
    assert int(row.sum()) == 112443
    assert int(row.min()) == 31
    assert int(row.max()) == 253


def test_grayscale_deterministic_across_layouts():
    """扁平 channel-first 字节与 [32,32,3] 数组给出完全相同的输出。"""
    img = load_image("test", 0)
    flat = np.concatenate([img[:, :, c].reshape(-1) for c in range(3)])
    g1 = rgb_to_gray(img)
    g2 = rgb_to_gray(flat.tobytes())
    assert np.array_equal(g1, g2)

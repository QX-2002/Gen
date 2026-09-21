"""确定性的整数 RGB -> 灰度转换。

固定整数公式（不依赖 PIL/OpenCV 的隐式默认值，跨
CPU/GPU/机器逐字节一致）：：

    gray = (299 * R + 587 * G + 114 * B + 500) // 1000
    gray = gray.astype(np.uint8)

对于 CIFAR-10 布局，输出始终为 ``uint8[32, 32]``（row-major）。
"""

from __future__ import annotations

from typing import Union

import numpy as np

# 固定整数权重（总和 1000，+500 用于四舍五入）。
_W_R, _W_G, _W_B = 299, 587, 114
_ROUND = 500

__all__ = ["rgb_to_gray", "GRAY_WIDTH", "GRAY_HEIGHT"]

GRAY_WIDTH = 32
GRAY_HEIGHT = 32


def rgb_to_gray(rgb: Union[np.ndarray, bytes, bytearray], height: int = 32, width: int = 32) -> np.ndarray:
    """将 CIFAR-10 风格的 RGB 图像转换为确定性的 uint8 灰度图。

    Args:
        rgb: 要么是 ``uint8[H, W, 3]`` 数组，要么是恰好
            ``3 * H * W`` bytes 的扁平 buffer，采用 CIFAR channel-first 顺序
            （``[R*H*W, G*H*W, B*H*W]``）。
        height, width: 图像尺寸（默认 32x32）。

    Returns:
        ``np.uint8[height, width]`` row-major 灰度图。

    Raises:
        ValueError: 当输入尺寸与 ``3*H*W`` 不匹配或 dtype
            无法按字节解释时。
    """
    if isinstance(rgb, (bytes, bytearray)):
        arr = np.frombuffer(bytes(rgb), dtype=np.uint8)
        if arr.size != 3 * height * width:
            raise ValueError(
                f"expected {3*height*width} bytes for {height}x{width} RGB, got {arr.size}"
            )
        # CIFAR channel-first 布局：[R(1024), G(1024), B(1024)]
        r = arr[0 : height * width]
        g = arr[height * width : 2 * height * width]
        b = arr[2 * height * width : 3 * height * width]
    else:
        arr = np.asarray(rgb)
        if arr.ndim == 3 and arr.shape == (height, width, 3):
            r = arr[:, :, 0].reshape(-1)
            g = arr[:, :, 1].reshape(-1)
            b = arr[:, :, 2].reshape(-1)
        elif arr.ndim == 1 and arr.size == 3 * height * width:
            r = arr[0 : height * width]
            g = arr[height * width : 2 * height * width]
            b = arr[2 * height * width : 3 * height * width]
        else:
            raise ValueError(
                f"rgb must be uint8[{height},{width},3] or {3*height*width} bytes, "
                f"got shape {arr.shape}"
            )

    gray = (np.asarray(r, dtype=np.int64) * _W_R
            + np.asarray(g, dtype=np.int64) * _W_G
            + np.asarray(b, dtype=np.int64) * _W_B
            + _ROUND) // 1000
    return gray.astype(np.uint8).reshape(height, width)


def gray_to_bytes(gray: np.ndarray) -> bytes:
    """灰度图的 row-major 序列化（即 frame payload）。"""
    g = np.asarray(gray, dtype=np.uint8)
    return g.tobytes()

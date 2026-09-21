"""Decoder：DNA -> nibbles -> frame -> 灰度字节（torch-free）。

解码**仅**依赖：

* DNA 序列；
* 带版本号的 codebook（``artifacts/codebooks/codebook_v1.json``）；
* frame 协议（``dna_image.frame``）。

它从不加载 DNA-LM checkpoint、从不运行 Beam Search、从不读取
CIFAR-10 图像，也从不使用 sidecar payload。本模块（及其
导入链：``frame``、``codebook``、``grayscale``）必须在导入时
不依赖 PyTorch/numpy，以便 independent-decode 测试能在
从不导入 torch 的进程中运行。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from dna_image.codebook import Codebook
from dna_image.frame import Frame, nibbles_to_bytes, unpack_frame

__all__ = ["DecodedResult", "decode_dna", "decode_fixed_2bit"]

_BASE2BIT = {"A": 0, "C": 1, "G": 2, "T": 3}  # 与 encoder 相同：00->A 01->C 10->G 11->T


@dataclass
class DecodedResult:
    frame: Frame
    dna: str
    method: str
    payload: bytes
    image_id: int
    crc_ok: bool = True


def decode_dna(dna: str, codebook: Codebook, method: str = "codebook4") -> DecodedResult:
    """将 DNA 序列解码回经过校验的 frame。

    Args:
        dna: 逻辑 DNA 序列（仅含 A/C/G/T）。
        codebook: 冻结的 :class:`Codebook`。
        method: ``"codebook4"``（每个 nibble 通过 codebook 编码为 4 nt，1 bit/nt）
            或 ``"fixed_2bit"``（A/C/G/T -> 00/01/10/11，2 bits/nt）。

    Raises:
        ValueError: DNA 长度不是 4 的倍数（codebook4）、未知
            codeword、非 ACGT 字符，或 frame 校验失败
            （截断 / 垃圾数据 / CRC）。
    """
    if method == "fixed_2bit":
        return decode_fixed_2bit(dna)
    if method not in ("codebook4",):
        raise ValueError(f"未知解码方法: {method!r}")

    if len(dna) % 4 != 0:
        raise ValueError(
            f"DNA 长度 {len(dna)} 不是 4 的倍数（codebook4 要求每 4 nt 一个 codeword）"
        )
    nibbles = bytearray()
    for i in range(0, len(dna), 4):
        cw = dna[i : i + 4]
        nibbles.append(codebook.nibble_of(cw))
    data = nibbles_to_bytes(bytes(nibbles))
    frame = unpack_frame(data)
    return DecodedResult(
        frame=frame,
        dna=dna,
        method=method,
        payload=frame.payload,
        image_id=frame.image_id,
        crc_ok=True,
    )


def decode_fixed_2bit(dna: str) -> DecodedResult:
    """基线 decoder：2 bits/nt（A=00 C=01 G=10 T=11），并校验 frame。"""
    if len(dna) % 4 != 0:
        raise ValueError(f"fixed_2bit: DNA 长度 {len(dna)} 不是 4 的倍数")
    out = bytearray()
    for i in range(0, len(dna), 4):
        b = 0
        for ch in dna[i : i + 4]:
            if ch not in _BASE2BIT:
                raise ValueError(f"fixed_2bit: 非法碱基 {ch!r}")
            b = (b << 2) | _BASE2BIT[ch]
        out.append(b)
    frame = unpack_frame(bytes(out))
    return DecodedResult(
        frame=frame,
        dna=dna,
        method="fixed_2bit",
        payload=frame.payload,
        image_id=frame.image_id,
        crc_ok=True,
    )

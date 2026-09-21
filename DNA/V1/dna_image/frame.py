"""带版本号的二进制 frame 协议（torch-free，仅用 stdlib）。

Frame v1（网络字节序 / big-endian）：：

    magic          4 bytes   固定 ASCII b"D2I1"
    version        1 byte    1
    flags          1 byte    bit0 = 启用 ECC（v1 默认关闭）
    width          2 bytes   uint16 BE（默认 32）
    height         2 bytes   uint16 BE（默认 32）
    image_id       4 bytes   uint32 BE（CIFAR split 内的索引）
    payload_length 4 bytes   uint32 BE（默认 1024）
    payload        N bytes   row-major 灰度像素
    crc32          4 bytes   zlib.crc32，覆盖以上所有内容（magic..payload）

CRC 覆盖 header *和* payload（除 CRC 字段本身以外的
所有内容），因此 frame 中任意位置的单个 bit 变化都会被检测到。

解析规则：
* magic 错误 / version 未知 / 长度错误 -> ValueError
* 截断 / 尾随垃圾 -> ValueError
* CRC 不匹配 -> CRCError
* 相同输入始终产生逐字节相同的输出

由于整个 frame 是整数个字节，可以原生地拆分为
4-bit nibbles（见 :func:`frame_to_nibbles`）。
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "MAGIC",
    "FRAME_VERSION",
    "HEADER_SIZE",
    "CRC_SIZE",
    "Frame",
    "FrameError",
    "CRCError",
    "pack_frame",
    "unpack_frame",
    "frame_to_nibbles",
    "nibbles_to_bytes",
    "crc32_bytes",
]

MAGIC = b"D2I1"
FRAME_VERSION = 1
HEADER_SIZE = 4 + 1 + 1 + 2 + 2 + 4 + 4  # 18
CRC_SIZE = 4
FLAG_ECC = 0x01


class FrameError(ValueError):
    """frame 协议错误的基类。"""


class CRCError(FrameError):
    """当 CRC32 不匹配时抛出。"""


@dataclass(frozen=True)
class Frame:
    version: int
    flags: int
    width: int
    height: int
    image_id: int
    payload: bytes

    @property
    def ecc_enabled(self) -> bool:
        return bool(self.flags & FLAG_ECC)

    @property
    def payload_length(self) -> int:
        return len(self.payload)


def crc32_bytes(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def pack_frame(
    payload: bytes,
    image_id: int,
    width: int = 32,
    height: int = 32,
    version: int = FRAME_VERSION,
    flags: int = 0,
) -> bytes:
    """将 frame 序列化为字节（big-endian，确定性）。"""
    if version != FRAME_VERSION:
        raise FrameError(f"不支持的 frame version: {version}")
    if not isinstance(payload, (bytes, bytearray)):
        raise TypeError("payload 必须是 bytes")
    if len(payload) > 0xFFFFFFFF:
        raise FrameError("payload 过长")
    for name, val, lo, hi in (("width", width, 1, 65535), ("height", height, 1, 65535)):
        if not (lo <= val <= hi):
            raise FrameError(f"{name}={val} 超出 uint16 范围")
    if not (0 <= image_id <= 0xFFFFFFFF):
        raise FrameError(f"image_id={image_id} 超出 uint32 范围")

    header = struct.pack(
        ">4sBBHHII", MAGIC, version, flags, width, height, image_id, len(payload)
    )
    body = header + bytes(payload)
    crc = struct.pack(">I", crc32_bytes(body))
    return body + crc


def unpack_frame(data: bytes, require_version: Optional[int] = FRAME_VERSION) -> Frame:
    """解析并校验 frame；抛出 :class:`FrameError`/``CRCError``。"""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("data 必须是 bytes")
    if len(data) < HEADER_SIZE + CRC_SIZE:
        raise FrameError(
            f"frame 截断: 至少需要 {HEADER_SIZE + CRC_SIZE} bytes，实际 {len(data)}"
        )
    magic, version, flags, width, height, image_id, payload_length = struct.unpack(
        ">4sBBHHII", data[:HEADER_SIZE]
    )
    if magic != MAGIC:
        raise FrameError(f"magic 错误: {magic!r}，期望 {MAGIC!r}")
    if version != FRAME_VERSION:
        raise FrameError(f"未知 frame version: {version}（期望 {FRAME_VERSION}）")
    if require_version is not None and version != require_version:
        raise FrameError(f"version 不匹配: {version} != {require_version}")
    if payload_length > len(data) - HEADER_SIZE - CRC_SIZE:
        raise FrameError(
            f"frame 截断: 声明 payload {payload_length} bytes，但只有 "
            f"{len(data) - HEADER_SIZE - CRC_SIZE} 可用"
        )
    end = HEADER_SIZE + payload_length
    if len(data) != end + CRC_SIZE:
        raise FrameError(
            f"frame 尾随垃圾: 期望总长 {end + CRC_SIZE}，实际 {len(data)}"
        )
    payload = bytes(data[HEADER_SIZE:end])
    stored_crc = struct.unpack(">I", data[end : end + CRC_SIZE])[0]
    if crc32_bytes(data[:end]) != stored_crc:
        raise CRCError("CRC32 校验失败（frame 内容被修改或损坏）")
    return Frame(
        version=version, flags=flags, width=width, height=height,
        image_id=image_id, payload=payload,
    )


def frame_to_nibbles(data: bytes) -> bytes:
    """将 frame 字节串拆分为 big-endian 的 4-bit nibbles（0..15）。"""
    out = bytearray(len(data) * 2)
    for i, b in enumerate(data):
        out[2 * i] = b >> 4
        out[2 * i + 1] = b & 0x0F
    return bytes(out)


def nibbles_to_bytes(nibbles: bytes) -> bytes:
    """将 4-bit nibbles 重新组合为字节（高 nibble 在前）。"""
    if len(nibbles) % 2 != 0:
        raise FrameError(f"nibble 数必须是偶数才能重组为字节，实际 {len(nibbles)}")
    out = bytearray(len(nibbles) // 2)
    for i in range(0, len(nibbles), 2):
        hi, lo = nibbles[i], nibbles[i + 1]
        if hi > 15 or lo > 15:
            raise FrameError(f"非法 nibble 值: {(hi, lo)}")
        out[i // 2] = (hi << 4) | lo
    return bytes(out)

"""用于 VQ-VAE latent indices 的精确、轻依赖序列化。

一张 32x32 的 MVP 图像由 64 个 uint8 索引（8x8 latent grid）表示。
本模块负责字节级 payload/frame 契约，并有意识地独立于遗留的
``dna_image`` 包以及任何 DNA 编解码器。
"""
from __future__ import annotations

import binascii
import struct
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple, Union

import torch

__all__ = [
    "MAGIC", "VERSION", "HEADER_SIZE", "ImagePayload",
    "encode_latent", "decode_latent", "latent_to_bytes", "bytes_to_latent",
    "pack_payload", "unpack_payload", "pack_image_payload", "unpack_image_payload",
    "payload_crc32", "payload_metadata",
]

MAGIC = b"DMPV"
VERSION = 1
WIDTH = HEIGHT = 32
LATENT_SIDE = 8
LATENT_COUNT = 64
INDEX_WIDTH_BITS = 8
# magic、version、flags、width、height、latent_count、payload_length、
# image_id、crc32(payload)。小端序是 wire contract 的一部分。
_HEADER = struct.Struct("<4sBBHHHIII")
HEADER_SIZE = _HEADER.size


@dataclass(frozen=True)
class ImagePayload:
    """解码后的帧及其经过校验的 latent 字节。"""

    indices: torch.Tensor
    image_id: int = 0
    width: int = WIDTH
    height: int = HEIGHT
    flags: int = 0
    version: int = VERSION
    crc32: int = 0

    @property
    def payload(self) -> bytes:
        return latent_to_bytes(self.indices)

    @property
    def payload_length(self) -> int:
        return len(self.payload)

    @property
    def metadata(self) -> dict:
        return payload_metadata(self)


def _as_indices(indices: Any) -> torch.Tensor:
    if isinstance(indices, torch.Tensor):
        result = indices.detach().to(device="cpu")
    else:
        # VQVAE 已经要求导入 torch；这里同时兼容 numpy 数组，
        # 而无需把 numpy 加入包 API。
        result = torch.as_tensor(indices)
    if result.ndim == 3 and result.shape[0] == 1:
        result = result[0]
    if tuple(result.shape) != (LATENT_SIDE, LATENT_SIDE):
        raise ValueError(f"latent indices must have shape (8,8), got {tuple(result.shape)}")
    if result.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.long):
        raise TypeError("latent indices must be an integer array/tensor")
    result = result.to(torch.int64)
    if bool((result < 0).any()) or bool((result > 255).any()):
        raise ValueError("latent indices must be in [0, 255]")
    return result


def latent_to_bytes(indices: Any) -> bytes:
    """将 8x8 索引网格按行优先序列化为恰好 64 字节。"""
    vals = _as_indices(indices).reshape(-1)
    return bytes(int(x) for x in vals.tolist())


def bytes_to_latent(data: Union[bytes, bytearray, memoryview], *, as_tensor: bool = True) -> Union[torch.Tensor, bytes]:
    """按行优先顺序反序列化恰好 64 个 latent 字节。"""
    raw = bytes(data)
    if len(raw) != LATENT_COUNT:
        raise ValueError(f"latent payload must be exactly 64 bytes, got {len(raw)}")
    if as_tensor:
        return torch.tensor(list(raw), dtype=torch.long).reshape(LATENT_SIDE, LATENT_SIDE)
    return raw


# 为偏好 encode/decode 术语的调用方提供清晰的别名。
encode_latent = latent_to_bytes
decode_latent = bytes_to_latent


def payload_crc32(payload: Union[bytes, bytearray, memoryview]) -> int:
    """返回帧格式要求使用的无符号 CRC-32。"""
    return binascii.crc32(bytes(payload)) & 0xFFFFFFFF


def pack_payload(
    indices: Any,
    image_id: int = 0,
    *,
    width: int = WIDTH,
    height: int = HEIGHT,
    flags: int = 0,
    version: int = VERSION,
) -> bytes:
    """打包 latent indices 与带校验的帧头。

    帧中包含恢复 latent grid 所需的全部信息；解包时不查阅任何
    sidecar 图像或原始 payload。
    """
    payload = latent_to_bytes(indices)
    for name, value in (("width", width), ("height", height), ("image_id", image_id), ("flags", flags), ("version", version)):
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if width != WIDTH or height != HEIGHT:
        raise ValueError("MVP payload dimensions must be 32x32")
    if not 0 <= flags <= 255 or not 0 <= version <= 255:
        raise ValueError("flags/version must fit in one byte")
    if not 0 <= image_id <= 0xFFFFFFFF:
        raise ValueError("image_id must fit in uint32")
    header = _HEADER.pack(MAGIC, version, flags, width, height, LATENT_COUNT,
                          len(payload), image_id, payload_crc32(payload))
    return header + payload


pack_image_payload = pack_payload


def unpack_payload(frame: Union[bytes, bytearray, memoryview], *, expected_version: int = VERSION) -> ImagePayload:
    """校验并解包一帧，任何不匹配均抛出 ``ValueError``。"""
    raw = bytes(frame)
    if len(raw) < HEADER_SIZE:
        raise ValueError("truncated payload header")
    magic, version, flags, width, height, count, payload_length, image_id, crc = _HEADER.unpack(raw[:HEADER_SIZE])
    if magic != MAGIC:
        raise ValueError(f"invalid payload magic: {magic!r}")
    if version != expected_version:
        raise ValueError(f"unsupported payload version: {version}")
    if width != WIDTH or height != HEIGHT:
        raise ValueError(f"unsupported image dimensions: {width}x{height}")
    if count != LATENT_COUNT or payload_length != LATENT_COUNT:
        raise ValueError(f"invalid latent length: count={count}, payload_length={payload_length}")
    if len(raw) != HEADER_SIZE + payload_length:
        raise ValueError(f"truncated or trailing payload: expected {HEADER_SIZE + payload_length} bytes, got {len(raw)}")
    payload = raw[HEADER_SIZE:]
    actual = payload_crc32(payload)
    if actual != crc:
        raise ValueError(f"payload CRC mismatch: expected {crc:08x}, got {actual:08x}")
    return ImagePayload(indices=bytes_to_latent(payload), image_id=image_id,
                        width=width, height=height, flags=flags,
                        version=version, crc32=crc)


unpack_image_payload = unpack_payload


def payload_metadata(payload: Union[ImagePayload, Mapping[str, Any]], **extra: Any) -> dict:
    """返回可安全写入 JSON 的协议元数据，供日志/checkpoint manifest 使用。"""
    if isinstance(payload, ImagePayload):
        fields = {"version": payload.version, "magic": MAGIC.decode("ascii"),
                  "image_id": payload.image_id, "width": payload.width,
                  "height": payload.height, "latent_grid": [8, 8],
                  "latent_count": LATENT_COUNT, "index_width_bits": INDEX_WIDTH_BITS,
                  "payload_length": payload.payload_length,
                  "crc32": f"{payload.crc32:08x}"}
    else:
        fields = dict(payload)
    fields.update(extra)
    return fields

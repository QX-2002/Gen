"""独立的确定性 frame 协议，带 magic、version 和 CRC-32。

Frame 自定界且不依赖 torch。  线上布局为大端：::

    magic(4) version(1) codec_id(1) payload_type(1) flags(1)
    image_id(4) width(2) height(2) payload_length(4)
    payload bytes（或可选的 RS 编码字节） crc32(4)

校验和覆盖完整头部和编码后的 payload。  Reed-Solomon 为可选，仅在需要时
导入；:mod:`dna_image` 从不被修改。
"""
from __future__ import annotations
import struct, zlib
from dataclasses import dataclass
from typing import Optional

MAGIC = b"DNAM"
FRAME_VERSION = 1
VERSION = FRAME_VERSION
FLAG_ECC = 0x01
_HEADER = struct.Struct(">4sBBBBIHHI")
HEADER_SIZE = _HEADER.size
CRC_SIZE = 4

class FrameError(ValueError):
    """格式错误或不受支持的 frame。"""
class CRCError(FrameError):
    """Frame CRC 不匹配。"""

@dataclass(frozen=True, init=False)
class Frame:
    payload: bytes
    image_id: int
    width: int
    height: int
    flags: int
    codec_id: int
    payload_type: int
    version: int
    ecc_parity: int
    encoded_payload: bytes | None

    def __init__(self, payload: bytes, image_id: int = 0, width: int = 0,
                 height: int = 0, flags: int = 0, codec_id: int = 1,
                 payload_type: int = 0, version: int = FRAME_VERSION,
                 ecc_parity: int = 0, encoded_payload: bytes | None = None):
        if version != FRAME_VERSION:
            raise FrameError(f"unsupported frame version: {version}")
        if not (0 <= int(image_id) <= 0xFFFFFFFF):
            raise FrameError("image_id must fit uint32")
        if not (0 <= int(width) <= 0xFFFF and 0 <= int(height) <= 0xFFFF):
            raise FrameError("width and height must fit uint16")
        if (int(width) == 0) != (int(height) == 0):
            raise FrameError("width and height must both be zero or both positive")
        for name, value in (("codec_id", codec_id), ("payload_type", payload_type), ("flags", flags)):
            if not 0 <= int(value) <= 0xFF:
                raise FrameError(f"{name} must fit uint8")
        object.__setattr__(self, "payload", bytes(payload))
        object.__setattr__(self, "image_id", int(image_id))
        object.__setattr__(self, "width", int(width))
        object.__setattr__(self, "height", int(height))
        object.__setattr__(self, "flags", int(flags))
        object.__setattr__(self, "codec_id", int(codec_id))
        object.__setattr__(self, "payload_type", int(payload_type))
        object.__setattr__(self, "version", int(version))
        object.__setattr__(self, "ecc_parity", int(ecc_parity))
        object.__setattr__(self, "encoded_payload", encoded_payload)

    @property
    def ecc_enabled(self) -> bool:
        return bool(self.flags & FLAG_ECC)
    @property
    def payload_length(self) -> int:
        return len(self.payload)

    def to_bytes(self, *, ecc_parity: Optional[int] = None) -> bytes:
        p = self.ecc_parity if ecc_parity is None else ecc_parity
        return pack_frame(self.payload, image_id=self.image_id, width=self.width, height=self.height,
                          flags=self.flags, codec_id=self.codec_id, payload_type=self.payload_type,
                          version=self.version, ecc_parity=p)

    @classmethod
    def from_bytes(cls, data: bytes, **kwargs) -> "Frame":
        return unpack_frame(data, **kwargs)


def crc32_bytes(data: bytes) -> int:
    return zlib.crc32(bytes(data)) & 0xFFFFFFFF


def pack_frame(payload: bytes, image_id: int = 0, width: int = 0, height: int = 0,
               version: int = FRAME_VERSION, flags: int = 0, codec_id: int = 1,
               payload_type: int = 0, ecc_parity: int = 0, *, parity: Optional[int] = None) -> bytes:
    if parity is not None:
        ecc_parity = parity
    if version != FRAME_VERSION:
        raise FrameError(f"unsupported frame version: {version}")
    raw = bytes(payload)
    if not 0 <= int(ecc_parity) <= 254:
        raise FrameError("ecc_parity must be in 0..254")
    encoded = raw
    out_flags = int(flags)
    if ecc_parity:
        from .ecc import rs_split_encode
        encoded = rs_split_encode(raw, int(ecc_parity))
        out_flags |= FLAG_ECC
    header = _HEADER.pack(MAGIC, FRAME_VERSION, int(codec_id), int(payload_type), out_flags,
                          int(image_id), int(width), int(height), len(raw))
    body = header + encoded
    return body + struct.pack(">I", crc32_bytes(body))


def unpack_frame(data: bytes, require_version: Optional[int] = FRAME_VERSION,
                 ecc_parity: Optional[int] = None, *, parity: Optional[int] = None) -> Frame:
    if parity is not None:
        ecc_parity = parity
    blob = bytes(data)
    if len(blob) < HEADER_SIZE + CRC_SIZE:
        raise FrameError("truncated frame")
    magic, version, codec, payload_type, flags, image_id, width, height, n = _HEADER.unpack(blob[:HEADER_SIZE])
    if magic != MAGIC:
        raise FrameError(f"bad magic: {magic!r}")
    if version != FRAME_VERSION or (require_version is not None and version != require_version):
        raise FrameError(f"unsupported frame version: {version}")
    encoded = blob[HEADER_SIZE:-CRC_SIZE]
    stored = struct.unpack(">I", blob[-CRC_SIZE:])[0]
    if flags & FLAG_ECC:
        if not ecc_parity:
            raise FrameError("ECC frame requires ecc_parity")
        if len(encoded) % 255:
            raise FrameError("invalid RS payload length")
        from .ecc import rs_split_decode, rs_split_encode
        ok, raw = rs_split_decode(encoded, int(ecc_parity), int(n))
        if not ok:
            raise CRCError("RS ECC could not correct payload")
        canonical = _HEADER.pack(MAGIC, version, codec, payload_type, flags, image_id, width, height, n) + rs_split_encode(raw, int(ecc_parity))
        if crc32_bytes(canonical) != stored:
            raise CRCError("CRC32 mismatch")
        payload = raw
    else:
        if len(encoded) != n:
            raise FrameError("frame payload length mismatch")
        if crc32_bytes(blob[:-CRC_SIZE]) != stored:
            raise CRCError("CRC32 mismatch")
        payload = encoded
    return Frame(payload, image_id, width, height, flags, codec, payload_type, version,
                 int(ecc_parity or 0) if flags & FLAG_ECC else 0, encoded)


def build_frame(payload: bytes, **kwargs) -> bytes:
    return pack_frame(payload, **kwargs)
def parse_frame(data: bytes, **kwargs) -> Frame:
    return unpack_frame(data, **kwargs)
def frame_to_nibbles(data: bytes) -> bytes:
    out = bytearray(len(data) * 2)
    for i, b in enumerate(bytes(data)):
        out[2*i], out[2*i+1] = b >> 4, b & 15
    return bytes(out)
def nibbles_to_bytes(nibbles: bytes) -> bytes:
    n = bytes(nibbles)
    if len(n) % 2:
        raise FrameError("nibble count must be even")
    if any(x > 15 for x in n):
        raise FrameError("invalid nibble value")
    return bytes((n[i] << 4) | n[i+1] for i in range(0, len(n), 2))

__all__ = ["MAGIC", "FRAME_VERSION", "VERSION", "FLAG_ECC", "HEADER_SIZE", "CRC_SIZE", "Frame", "FrameError", "CRCError", "crc32_bytes", "pack_frame", "unpack_frame", "build_frame", "parse_frame", "frame_to_nibbles", "nibbles_to_bytes"]

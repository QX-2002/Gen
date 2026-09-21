"""Frame 协议测试（spec §18 第 3-4、17 项）。"""

from __future__ import annotations

import struct

import pytest

from dna_image.frame import (
    MAGIC,
    CRCError,
    Frame,
    FrameError,
    crc32_bytes,
    frame_to_nibbles,
    nibbles_to_bytes,
    pack_frame,
    unpack_frame,
)

pytestmark = pytest.mark.frame

GOLDEN = bytes.fromhex(
    "4432493101000020002000000007000000080001020304050607e0c1f094"
)


def test_frame_golden_vector():
    fb = pack_frame(bytes(range(8)), image_id=7, width=32, height=32)
    assert fb == GOLDEN


def test_frame_roundtrip():
    payload = bytes(range(256)) * 4  # 1024 bytes
    fb = pack_frame(payload, image_id=12345, width=32, height=32)
    frame = unpack_frame(fb)
    assert frame.payload == payload
    assert frame.image_id == 12345
    assert frame.width == 32 and frame.height == 32
    assert frame.version == 1
    assert frame.ecc_enabled is False
    assert frame.payload_length == 1024


def test_frame_deterministic():
    payload = bytes([7, 13, 42]) * 100
    assert pack_frame(payload, image_id=9) == pack_frame(payload, image_id=9)


def test_crc_detects_single_bit_flip():
    fb = bytearray(pack_frame(b"\x00" * 1024, image_id=0))
    fb[0] ^= 0x01  # 翻转 magic 中的一位 -> FrameError（magic 错误）
    with pytest.raises((FrameError, CRCError)):
        unpack_frame(bytes(fb))
    fb2 = bytearray(pack_frame(b"\x00" * 1024, image_id=0))
    fb2[20] ^= 0x80  # 翻转 payload 中的一位 -> CRC 不匹配
    with pytest.raises(CRCError):
        unpack_frame(bytes(fb2))
    fb3 = bytearray(pack_frame(b"\x00" * 1024, image_id=0))
    fb3[-1] ^= 0x01  # 翻转存储的 CRC 本身中的一位 -> CRC 不匹配
    with pytest.raises(CRCError):
        unpack_frame(bytes(fb3))


def test_frame_truncation_and_garbage():
    fb = pack_frame(b"\x01" * 100, image_id=3)
    with pytest.raises(FrameError):
        unpack_frame(fb[:-5])                     # 截断
    with pytest.raises(FrameError):
        unpack_frame(fb + b"EXTRA")               # 尾部垃圾数据
    with pytest.raises(FrameError):
        unpack_frame(fb[:8])                      # 过短


def test_unknown_version_and_magic():
    fb = bytearray(pack_frame(b"x" * 10, image_id=1))
    fb[4] = 99  # 版本
    with pytest.raises(FrameError):
        unpack_frame(bytes(fb))
    fb2 = bytearray(pack_frame(b"x" * 10, image_id=1))
    fb2[0:4] = b"XXXX"
    with pytest.raises(FrameError):
        unpack_frame(bytes(fb2))


def test_payload_length_field_consistent():
    payload = b"\xab" * 777
    fb = pack_frame(payload, image_id=5)
    n = struct.unpack(">I", fb[14:18])[0]
    assert n == 777


def test_nibbles_roundtrip():
    data = bytes(range(256))
    nib = frame_to_nibbles(data)
    assert len(nib) == 512
    assert nibbles_to_bytes(nib) == data
    with pytest.raises(FrameError):
        nibbles_to_bytes(b"\x01\x02\x03")  # nibble 数量为奇数
    with pytest.raises(FrameError):
        nibbles_to_bytes(b"\x10")          # nibble > 15


def test_crc32_known_value():
    assert crc32_bytes(b"123456789") == 0xCBF43926

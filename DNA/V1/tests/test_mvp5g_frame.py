"""MVP5-G P5G frame 测试：布局、CRC、latent 熵编码。"""
from __future__ import annotations

import random

import pytest

from dna_mvp.mvp5g_frame import (
    LatentHuffmanTable,
    P5G_FLAG_LATENT_ENTROPY,
    P5G_HEADER_SIZE,
    P5G_CRC_SIZE,
    P5GFrameError,
    P5GCRCError,
    empirical_entropy_bits,
    frame_content_hash,
    pack_p5g_frame,
    unpack_p5g_frame,
)


def _latents(rng, n=64):
    return bytes(rng.randrange(256) for _ in range(n))


def test_header_size_is_stable():
    assert P5G_HEADER_SIZE == 23
    assert P5G_CRC_SIZE == 4


def test_raw_frame_roundtrip():
    rng = random.Random(0)
    lat = _latents(rng)
    blob = pack_p5g_frame(lat, image_id=11, nonce=1234, width=32, height=32)
    frame = unpack_p5g_frame(blob)
    assert frame.payload == lat
    assert frame.image_id == 11 and frame.nonce == 1234
    assert frame.latent_grid == 8 and frame.latent_count == 64
    assert not frame.entropy_coded
    assert frame.to_bytes() == blob


def test_raw_frame_rejects_wrong_payload_length():
    with pytest.raises(P5GFrameError):
        pack_p5g_frame(b"short")
    with pytest.raises(P5GFrameError):
        pack_p5g_frame(bytes(64), latent_grid=4, latent_count=64)


def test_crc_detects_silent_byte_error():
    rng = random.Random(1)
    blob = bytearray(pack_p5g_frame(_latents(rng)))
    blob[P5G_HEADER_SIZE] ^= 0x01  # 翻转一个 payload 字节，而不是 version
    with pytest.raises(P5GCRCError):
        unpack_p5g_frame(bytes(blob))


def test_bad_magic_and_version():
    rng = random.Random(2)
    blob = pack_p5g_frame(_latents(rng))
    bad = b"XXX" + bytes(blob[3:])
    with pytest.raises(P5GFrameError):
        unpack_p5g_frame(bad)
    with pytest.raises(P5GFrameError):
        unpack_p5g_frame(blob, require_version=99)


def test_truncated_and_trailing():
    rng = random.Random(3)
    blob = pack_p5g_frame(_latents(rng))
    with pytest.raises(P5GFrameError):
        unpack_p5g_frame(blob[:-1])
    with pytest.raises(P5GFrameError):
        unpack_p5g_frame(blob + b"\x00")


def test_entropy_frame_roundtrip():
    rng = random.Random(4)
    samples = [rng.randrange(256) for _ in range(40000)]
    table = LatentHuffmanTable.fit(samples)
    assert len(table.codes) == 256
    for symbol in range(256):
        assert symbol in table.codes
    for _ in range(40):
        lat = _latents(rng)
        blob = pack_p5g_frame(lat, nonce=7, flags=P5G_FLAG_LATENT_ENTROPY,
                              entropy_table=table)
        frame = unpack_p5g_frame(blob, entropy_table=table)
        assert frame.payload == lat
        assert frame.entropy_coded
        assert frame.raw_payload == table.encode(lat, count=64)


def test_entropy_table_is_deterministic_and_prefix_free():
    rng = random.Random(5)
    samples = [rng.randrange(256) for _ in range(5000)]
    a = LatentHuffmanTable.fit(samples)
    b = LatentHuffmanTable.fit(samples)
    assert a.codes == b.codes
    assert a.content_hash() == b.content_hash()
    codes = list(a.codes.values())
    for i, x in enumerate(codes):
        for j, y in enumerate(codes):
            if i != j:
                assert not y.startswith(x)


def test_entropy_table_skewed_is_shorter_than_nominal():
    rng = random.Random(6)
    samples = []
    for _ in range(20000):
        samples.append(0 if rng.random() < 0.9 else rng.randrange(1, 256))
    table = LatentHuffmanTable.fit(samples)
    entropy = empirical_entropy_bits(samples)
    assert entropy < 3.0
    assert table.average_code_length() < 8.0


def test_entropy_requires_table():
    rng = random.Random(7)
    with pytest.raises(P5GFrameError):
        pack_p5g_frame(_latents(rng), flags=P5G_FLAG_LATENT_ENTROPY)
    blob = None
    table = LatentHuffmanTable.fit(list(range(256)) * 10)
    blob = pack_p5g_frame(_latents(rng), flags=P5G_FLAG_LATENT_ENTROPY,
                          entropy_table=table)
    with pytest.raises(P5GFrameError):
        unpack_p5g_frame(blob)


def test_frame_content_hash_changes_with_payload():
    rng = random.Random(8)
    a = pack_p5g_frame(_latents(rng))
    b = pack_p5g_frame(_latents(rng))
    assert frame_content_hash(a) != frame_content_hash(b)


def test_decoder_needs_no_original_image():
    """frame 自带一切；unpack 从不接触 CIFAR 或 sidecar。"""
    rng = random.Random(9)
    lat = _latents(rng)
    blob = pack_p5g_frame(lat, image_id=12345)
    frame = unpack_p5g_frame(blob)
    assert frame.payload == lat
    assert frame.image_id == 12345

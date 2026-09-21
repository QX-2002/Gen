import random
import pytest
from dna_mvp.ecc import (rs_encode, rs_decode, rs_split_encode, rs_split_decode, rs_syndromes)
from dna_mvp.frame import pack_frame, unpack_frame, CRCError, FLAG_ECC


def test_rs_roundtrip_and_systematic():
    rng = random.Random(0)
    for nsym in (2, 4, 8, 16, 32):
        data = bytes(rng.randrange(256) for _ in range(255 - nsym))
        block = rs_encode(data, nsym)
        assert block[:len(data)] == data
        assert max(rs_syndromes(block, nsym)) == 0
        ok, decoded = rs_decode(block, nsym)
        assert ok and decoded == data


def test_rs_corrects_up_to_capacity():
    rng = random.Random(1)
    for nsym in (4, 8, 16):
        data = bytes(rng.randrange(256) for _ in range(255 - nsym))
        block = bytearray(rs_encode(data, nsym))
        for pos in rng.sample(range(255), nsym // 2):
            block[pos] ^= rng.randrange(1, 256)
        ok, decoded = rs_decode(bytes(block), nsym)
        assert ok and decoded == data


def test_rs_split_roundtrip_and_truncation():
    rng = random.Random(2)
    for n in (0, 1, 100, 224, 225, 1000):
        data = bytes(rng.randrange(256) for _ in range(n))
        encoded = rs_split_encode(data, 16)
        ok, decoded = rs_split_decode(encoded, 16, len(data))
        assert ok and decoded == data


def test_frame_ecc_roundtrip_and_correction():
    payload = bytes(range(64))
    raw = pack_frame(payload, image_id=3, width=32, height=32, ecc_parity=16)
    frame = unpack_frame(raw, ecc_parity=16)
    assert frame.payload == payload and frame.ecc_enabled
    corrupted = bytearray(raw)
    corrupted[30] ^= 0x5A  # 位于 RS-encoded payload 内
    recovered = unpack_frame(bytes(corrupted), ecc_parity=16)
    assert recovered.payload == payload


def test_frame_crc_detects_corruption_without_ecc():
    raw = bytearray(pack_frame(b"payload", image_id=1))
    raw[0] ^= 0xFF
    with pytest.raises((CRCError, Exception)):
        unpack_frame(bytes(raw))

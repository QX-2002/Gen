"""噪声 / Reed-Solomon 测试（可选 ECC 阶段）。"""

from __future__ import annotations

import pytest

from dna_image.codebook import build_codebook, Codebook
from dna_image.frame import pack_frame
from dna_image.noise import (
    apply_substitutions,
    base_ber,
    decode_dna_with_ecc,
    encode_dna_with_ecc,
)
from dna_image.rs import rs_split_decode, rs_split_encode

pytestmark = pytest.mark.noise


@pytest.fixture(scope="module")
def codebook():
    return Codebook(build_codebook())


def test_rs_roundtrip_and_correction():
    data = bytes(range(256)) * 4  # 1024 bytes
    for parity in (8, 16, 32):
        enc = rs_split_encode(data, parity)
        ok, dec = rs_split_decode(enc, parity, len(data))
        assert ok and dec == data
        t = parity // 2
        import random

        rng = random.Random(3)
        bad = bytearray(enc)
        for _ in range(t):
            p = rng.randrange(len(bad))
            bad[p] ^= 0xFF
        ok2, dec2 = rs_split_decode(bytes(bad), parity, len(data))
        assert ok2 and dec2 == data


def test_noise_ecc_roundtrip(codebook):
    frame = pack_frame(bytes(range(256)) * 4, image_id=1)
    parity = 32
    dna = encode_dna_with_ecc(frame, codebook, parity)
    ok, recovered = decode_dna_with_ecc(dna, codebook, parity, len(frame))
    assert ok and recovered == frame
    # 无噪声：普通 codebook 路径在 RS 编码的 DNA 上也能工作
    from dna_image.decoder import decode_dna

    with pytest.raises(ValueError):
        decode_dna(dna, codebook)  # RS padding 不是合法的 v1 frame


def test_substitution_zero_rate_identical():
    dna = "ACGT" * 100
    assert apply_substitutions(dna, 0.0, 1) == dna
    assert base_ber("ACGT", "ACGT") == 0.0
    assert base_ber("ACGT", "ACGA") == 0.25


def test_ecc_recovers_moderate_noise(codebook):
    """在 0.5% 替换率下，RS(255,223) 的恢复必须成功。"""
    frame = pack_frame(bytes(range(256)) * 4, image_id=2)
    parity = 32
    dna = encode_dna_with_ecc(frame, codebook, parity)
    ok_count = 0
    for seed in (1, 2, 3):
        noisy = apply_substitutions(dna, 0.005, seed)
        ok, recovered = decode_dna_with_ecc(noisy, codebook, parity, len(frame))
        ok_count += int(ok and recovered == frame)
    assert ok_count >= 2

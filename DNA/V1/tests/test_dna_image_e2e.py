"""端到端测试：round-trips、独立解码、错误处理。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from dna_image.codebook import load_codebook
from dna_image.config import constraints_from_codec, load_codec_config
from dna_image.decoder import decode_dna
from dna_image.encoder import encode_image, fixed_2bit_encode
from dna_image.frame import CRCError, FrameError
from dna_image.grayscale import rgb_to_gray
from dna_image.search import SearchConfig

pytestmark = pytest.mark.e2e

CB_PATH = "artifacts/codebooks/codebook_v1.json"
CODEGEN = "configs/codec_v1.yaml"


@pytest.fixture(scope="module")
def codebook():
    return load_codebook(CB_PATH)


@pytest.fixture(scope="module")
def codec_cfg():
    return load_codec_config(CODEGEN)


def _encode(method, image_id=0, split="test", codebook=None, codec_cfg=None, **kw):
    cons = constraints_from_codec(codec_cfg)
    cfg = SearchConfig(method=method, seed=42, **kw)
    return encode_image(
        split, image_id, method, codebook=codebook, search_cfg=cfg, constraints=cons
    )


def _synthetic_gray(seed=3):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 256, size=(32, 32), dtype=np.uint8)


def test_synthetic_gray_roundtrip(codebook, codec_cfg):
    gray = _synthetic_gray()
    from dna_image.encoder import EncodedResult

    # 构造灰度恰好为 `gray` 的合成 RGB（gray,gray,gray）
    rgb = np.stack([gray, gray, gray], axis=-1)
    assert np.array_equal(rgb_to_gray(rgb), gray)
    # 直接通过 frame 路径编码合成灰度图
    from dna_image.frame import pack_frame, frame_to_nibbles
    from dna_image.search import run_search

    payload = gray.tobytes()
    fb = pack_frame(payload, image_id=99)
    for method, kw in (("random", {}), ("rule_greedy", {}), ("fixed_2bit", {})):
        if method == "fixed_2bit":
            dna = fixed_2bit_encode(fb)
            dec = decode_dna(dna, codebook, method="fixed_2bit")
        else:
            nibbles = frame_to_nibbles(fb)
            res = run_search(
                nibbles,
                codebook,
                SearchConfig(method=method, seed=42),
                constraints=constraints_from_codec(codec_cfg),
            )
            dec = decode_dna(res.dna, codebook)
        assert dec.payload == payload
        assert dec.crc_ok
        assert dec.frame.image_id == 99


def test_real_cifar_roundtrip_rule_greedy(codebook, codec_cfg):
    res = _encode("rule_greedy", 0, "test", codebook, codec_cfg)
    dec = decode_dna(res.dna, codebook)
    from dna_image.cifar import load_image_gray
    from dna_image.grayscale import gray_to_bytes

    assert dec.payload == gray_to_bytes(load_image_gray("test", 0))
    assert dec.frame.image_id == 0
    assert dec.crc_ok
    assert len(res.dna) % 4 == 0


def test_real_cifar_roundtrip_random(codebook, codec_cfg):
    res = _encode("random", 1, "test", codebook, codec_cfg)
    dec = decode_dna(res.dna, codebook)
    assert dec.frame.image_id == 1
    assert dec.crc_ok


def test_multi_image_recovery_100pct(codebook, codec_cfg):
    """无噪声的多图像恢复对每种 method 都必须达到 100%。"""
    from dna_image.cifar import load_image_gray
    from dna_image.grayscale import gray_to_bytes

    for method in ("random", "rule_greedy", "fixed_2bit"):
        ok = 0
        for image_id in (2, 3, 4):
            res = _encode(method, image_id, "test", codebook, codec_cfg)
            dec = decode_dna(res.dna, codebook, method="codebook4" if method != "fixed_2bit" else "fixed_2bit")
            orig = gray_to_bytes(load_image_gray("test", image_id))
            assert dec.payload == orig, (method, image_id)
            assert dec.crc_ok
            ok += 1
        assert ok == 3


def test_decode_errors(codebook):
    # 非法字符
    with pytest.raises(ValueError):
        decode_dna("ACGTACGTN", codebook)
    # 长度不是 4 的倍数
    with pytest.raises(ValueError, match="4 的倍数"):
        decode_dna("ACGTAC", codebook)
    # 未知 codeword（不在 codebook 中）
    with pytest.raises(ValueError, match="未知 codeword"):
        decode_dna("AAAA" * 10, codebook)
    # frame CRC 失败：翻转一个碱基后的合法 DNA -> 要么是未知
    # codeword，要么是 CRC 错误，绝不能静默成功
    res = None
    from dna_image.search import run_search
    from dna_image.frame import frame_to_nibbles, pack_frame

    nibbles = frame_to_nibbles(pack_frame(b"\x00" * 64, image_id=0))
    res = run_search(nibbles, codebook, SearchConfig(method="random", seed=5))
    dna = list(res.dna)
    dna[0] = "A" if dna[0] != "A" else "C"
    try:
        decode_dna("".join(dna), codebook)
        raise AssertionError("flipped base must not decode silently")
    except (ValueError, FrameError, CRCError):
        pass
    # 截断的 DNA
    with pytest.raises(ValueError):
        decode_dna(res.dna[: -4], codebook)


def test_decode_process_does_not_import_torch():
    """独立 decode 在从不 import torch 的全新进程中运行。"""
    script = (
        "import sys; sys.path.insert(0, '.'); "
        "from dna_image.decoder import decode_dna; "
        "from dna_image.codebook import load_codebook; "
        "import dna_image.frame as f; "
        "cb = load_codebook('artifacts/codebooks/codebook_v1.json'); "
        "fb = f.pack_frame(b'\\x01' * 16, image_id=3); "
        "nib = f.frame_to_nibbles(fb); "
        "import random; rng = random.Random(1); "
        "dna = ''.join(cb.candidates(n)[rng.randrange(8)] for n in nib); "
        "dec = decode_dna(dna, cb); "
        "assert dec.payload == b'\\x01' * 16 and dec.crc_ok; "
        "assert 'torch' not in sys.modules, 'torch must not be imported'; "
        "print('OK-torch-free')"
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert out.returncode == 0, out.stderr
    assert "OK-torch-free" in out.stdout

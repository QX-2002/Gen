"""参考模板（camouflage）codec 测试：round-trip、无模板
decode、确定性、identity 边界。"""

from __future__ import annotations

import random

import pytest

from dna_image.camouflage import (
    CamouflageConfig,
    decode_camouflage,
    encode_camouflage,
    measure_identity,
    pick_free_positions,
)
from dna_image.frame import pack_frame, unpack_frame

pytestmark = pytest.mark.camouflage


def _template(length, seed=4):
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(length))


def _frame():
    return pack_frame(bytes(range(256)) * 4, image_id=7)  # 1046 bytes


def test_config_consistency():
    cfg = CamouflageConfig()
    assert cfg.payload_bytes == 1046
    assert cfg.length == 41840
    assert cfg.n_free == 4184
    assert 0.90 <= cfg.worst_case_identity < cfg.expected_identity < 1.0
    assert abs(cfg.expected_identity - (1 - 0.75 * 4184 / 41840)) < 1e-12


def test_free_positions_deterministic_and_spread():
    cfg = CamouflageConfig()
    a = pick_free_positions(cfg.length, cfg.n_free, cfg.free_seed)
    b = pick_free_positions(cfg.length, cfg.n_free, cfg.free_seed)
    assert a == b
    assert len(a) == len(set(a)) == cfg.n_free
    assert all(0 <= p < cfg.length for p in a)


def test_roundtrip_real_frame():
    cfg = CamouflageConfig()
    template = _template(cfg.length)
    frame = _frame()
    dna = encode_camouflage(frame, template, cfg)
    assert len(dna) == cfg.length
    # fixed 位置跟随 template；free 位置承载 payload
    free = set(pick_free_positions(cfg.length, cfg.n_free, cfg.free_seed))
    assert all(dna[i] == template[i] for i in range(cfg.length) if i not in free)
    # decode 不需要 template
    recovered = decode_camouflage(dna, cfg)
    assert recovered == frame
    f = unpack_frame(recovered)  # CRC 错误时抛出异常 -> 隐含 CRC 正常
    assert f.image_id == 7


def test_identity_bound():
    cfg = CamouflageConfig()
    template = _template(cfg.length)
    frame = _frame()
    for _ in range(3):
        dna = encode_camouflage(frame, template, cfg)
        ident = measure_identity(dna, template)
        assert ident >= cfg.worst_case_identity - 1e-9
        assert ident <= cfg.expected_identity + 0.05  # 数据白化 -> 约等于 expected


def test_deterministic():
    cfg = CamouflageConfig()
    template = _template(cfg.length)
    frame = _frame()
    assert encode_camouflage(frame, template, cfg) == encode_camouflage(frame, template, cfg)


def test_verify_template_detects_corruption():
    cfg = CamouflageConfig()
    template = _template(cfg.length)
    frame = _frame()
    dna = encode_camouflage(frame, template, cfg)
    # 翻转一个 fixed 位置 -> verify_template 必须抛出异常（但普通 decode
    # 仍返回 payload，因为 fixed 位置不携带数据）
    free = set(pick_free_positions(cfg.length, cfg.n_free, cfg.free_seed))
    fixed = next(i for i in range(cfg.length) if i not in free)
    corrupted = list(dna)
    corrupted[fixed] = "A" if corrupted[fixed] != "A" else "C"
    corrupted = "".join(corrupted)
    with pytest.raises(ValueError, match="固定位置"):
        decode_camouflage(corrupted, cfg, verify_template=template)
    # payload 不变（fixed 位置不是数据载体）
    assert decode_camouflage(corrupted, cfg) == frame


def test_wrong_length_rejected():
    cfg = CamouflageConfig()
    with pytest.raises(ValueError):
        encode_camouflage(_frame(), _template(cfg.length - 1), cfg)
    with pytest.raises(ValueError):
        decode_camouflage(_template(cfg.length - 1), cfg)

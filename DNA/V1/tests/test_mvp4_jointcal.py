"""MVP4 joint-state calibrator 与 quantizer-regression 测试。"""
from __future__ import annotations

import math

from dna_mvp.cover import CoverWindow
from dna_mvp.jointcal import (
    build_joint_config, cover_homopolymer_bias, cover_representations,
    downsample_profile, resample, smooth_profile,
)
from dna_mvp.quantization import quantize_frequencies
from dna_mvp.softconstraint import SoftConstraintConfig, adjust_probabilities


def make_cover(n=64):
    local_gc = [0.3 + 0.2 * math.sin(2 * math.pi * i / n) for i in range(n)]
    local_cpg = [0.5 + 0.3 * math.cos(2 * math.pi * i / n) for i in range(n)]
    return CoverWindow(contig="chr21", start=0, length=512, gc=0.4,
                       local_gc=local_gc, cpg_oe=0.5, local_cpg=local_cpg,
                       homopolymer={1: 0.27, 2: 0.25, 3: 0.2})


def test_smooth_and_downsample_shapes():
    prof = [0.4] * 100
    assert len(smooth_profile(prof, 5)) == 100
    assert len(downsample_profile(prof, 8)) == 100
    assert len(resample(prof, 256)) == 256
    assert downsample_profile([], 8) == []


def test_cover_representations_keys_and_shapes():
    cv = make_cover()
    reps = cover_representations(cv, 256, smooth=4, n_knots=8)
    assert set(reps) == {"global", "window", "compressed"}
    for rep in reps.values():
        assert len(rep["gc"]) == 256 and len(rep["cpg"]) == 256
    # global 为常量
    assert len(set(reps["global"]["gc"])) == 1


def test_build_joint_config_and_adjust():
    base = SoftConstraintConfig(hard_max_homopolymer=6)
    cv = make_cover()
    reps = cover_representations(cv, 128, smooth=4)
    hom = cover_homopolymer_bias(cv, base.runlength_bias)
    cfg = build_joint_config(base, gc_profile=reps["window"]["gc"],
                             cpg_profile=reps["window"]["cpg"],
                             homopolymer_bias=hom, gc_strength=0.3, cpg_strength=0.1)
    assert isinstance(cfg, SoftConstraintConfig)
    assert len(cfg.gc_target_profile) == 128
    probs = adjust_probabilities({"A": 0.25, "C": 0.25, "G": 0.25, "T": 0.25},
                                 "ACGT" * 8, cfg)
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert all(0.0 <= v <= 1.0 for v in probs.values())


def test_quantizer_surplus_is_distributed():
    """回归测试：过去一个主导符号加上 min-one 修正会引发异常。"""
    probs = [1e-9, 0.00028376462823755436, 0.0020101411967100046, 0.9977060931750524]
    freq = quantize_frequencies(probs, 256)
    assert sum(freq) == 256
    assert all(f >= 1 for f in freq)
    # 主导符号保留最大频率
    assert freq[3] == max(freq)
    # 文档记录的小字母表行为保持不变
    assert quantize_frequencies([0, 1, 0, 0]) == [0, 1 << 16, 0, 0]

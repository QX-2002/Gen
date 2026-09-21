"""MVP3 Phase B cover-adaptive target 测试。"""
from __future__ import annotations

import numpy as np

from dna_mvp.baselines import UniformModel
from dna_mvp.cover import (
    CoverWindow, build_cover_window, build_manifest, gc_target_profile,
    to_constraint,
)
from dna_mvp.protocol2 import StreamCodec
from dna_mvp.softconstraint import SoftConstraintConfig


def synth_codes(gc_bins):
    """构建具有分段 GC profile 的 codes。"""
    parts = []
    for frac in gc_bins:
        n = 64
        n_gc = int(frac * n)
        arr = np.zeros(n, dtype=np.uint8)
        arr[:n_gc] = 1  # C
        arr[n_gc:] = 0  # A
        parts.append(arr)
    return np.concatenate(parts)


def test_build_cover_window_stats():
    codes = synth_codes([0.0, 0.5, 1.0, 0.5])
    w = build_cover_window(codes, "chrX", 0, len(codes), n_bins=8)
    assert w.gc == 0.5
    assert len(w.local_gc) == 8
    assert len(w.local_cpg) == 8


def test_gc_target_profile_length_and_range():
    codes = synth_codes([0.1, 0.4, 0.7, 0.4])
    w = build_cover_window(codes, "chrX", 0, len(codes), n_bins=8)
    prof = gc_target_profile(w, 200)
    assert len(prof) == 200
    assert all(0.2 <= v <= 0.62 for v in prof)


def test_manifest_roundtrip(tmp_path=None):
    codes = synth_codes([0.2, 0.5, 0.4, 0.6])
    m = build_manifest(codes, "chrX", n_windows=5, length=128, n_bins=16, seed=1)
    assert len(m.windows) == 5
    import tempfile, os
    p = os.path.join(tempfile.mkdtemp(), "m.json")
    m.save(p)
    from dna_mvp.cover import CoverManifest
    m2 = CoverManifest.load(p)
    assert len(m2.windows) == 5
    assert abs(m2.windows[0].gc - m.windows[0].gc) < 1e-12


def test_constraint_serialization_with_profiles():
    codes = synth_codes([0.2, 0.5, 0.4, 0.6])
    w = build_cover_window(codes, "chrX", 0, len(codes), n_bins=8)
    cfg = to_constraint(SoftConstraintConfig(runlength_bias={1: 0.3}), w, n_positions=128)
    blob = cfg.to_dict()
    from dna_mvp.softconstraint import SoftConstraintConfig as S
    cfg2 = S.from_dict(blob)
    assert tuple(cfg2.gc_target_profile) == tuple(cfg.gc_target_profile)
    assert tuple(cfg2.cpg_target_profile) == tuple(cfg.cpg_target_profile)
    assert cfg2.target_profile_scale == 1


def test_gc_controller_shifts_emitted_gc():
    codes = synth_codes([0.15, 0.15, 0.15, 0.15])
    win_lo = build_cover_window(codes, "chrX", 0, len(codes), n_bins=8)
    codes_hi = synth_codes([0.6, 0.6, 0.6, 0.6])
    win_hi = build_cover_window(codes_hi, "chrX", 0, len(codes_hi), n_bins=8)
    src = bytes(range(100))
    model = UniformModel()
    lo = to_constraint(SoftConstraintConfig(), win_lo, n_positions=1024,
                       gc_strength=1.5, cpg_strength=0.0)
    hi = to_constraint(SoftConstraintConfig(), win_hi, n_positions=1024,
                       gc_strength=1.5, cpg_strength=0.0)
    dna_lo = StreamCodec(model, lo, source_bytes=100).encode(src)
    dna_hi = StreamCodec(model, hi, source_bytes=100).encode(src)

    def gc(s):
        return (s.count("C") + s.count("G")) / len(s)
    assert gc(dna_hi) > gc(dna_lo) + 0.05

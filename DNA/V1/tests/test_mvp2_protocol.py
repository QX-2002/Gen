"""MVP2 protocol、soft-constraint 与 calibration 测试。"""
import random

import pytest
import torch

from dna_mvp.baselines import UniformModel
from dna_mvp.frame import pack_frame, unpack_frame
from dna_mvp.protocol2 import (MVP2Codec, StreamCodec, pack_stream_source,
                               parse_stream_source, source_size, Codec2Error)
from dna_mvp.softconstraint import (SoftConstraintConfig, adjust_probabilities,
                                    trailing_run, runlength_bias_from_stats,
                                    DeadEndError)
from dna_mvp.dna_lm import DNA_LM, DNA_LMConfig
from dna_mvp.calibration2 import (CompositeCalibration, fit_composite_calibration,
                                  collect_model_probs)


def _source(n, seed=0):
    rng = random.Random(seed)
    return bytes([0x50, 0x32]) + bytes(rng.randrange(256) for _ in range(n - 2))


def test_p2_header_roundtrip():
    frame = b"F" * 88
    src = pack_stream_source(frame, nonce=0xDEADBEEF)
    assert len(src) == source_size(88)
    info = parse_stream_source(src)
    assert info["frame"] == frame
    assert info["nonce"] == 0xDEADBEEF
    assert info["padding"] == b""


def test_stream_roundtrip_uniform_and_determinism():
    model = UniformModel()
    codec = StreamCodec(model, source_bytes=24)
    src = _source(24, seed=1)
    dna = codec.encode(src)
    assert dna == codec.encode(src)
    assert codec.decode(dna) == src
    assert set(dna) <= set("ACGT")


def test_stream_roundtrip_with_soft_constraint():
    model = UniformModel()
    cfg = SoftConstraintConfig(runlength_bias={1: -1.0, 2: -2.0, 3: -3.0})
    codec = StreamCodec(model, cfg, source_bytes=32)
    src = _source(32, seed=7)
    dna = codec.encode(src)
    assert codec.decode(dna) == src


def test_mvp2_frame_roundtrip_and_no_fixed_envelope():
    payload = bytes(range(64))
    frame = pack_frame(payload, image_id=5, width=32, height=32)
    assert len(frame) == 88
    model = UniformModel()
    codec = MVP2Codec(model, frame_len=len(frame), source_bytes=source_size(88))
    dna = codec.encode_frame(frame, nonce=12345)
    assert codec.decode_frame(dna) == frame
    # MVP2 没有固定的 192-nt envelope：对 800-bit 源进行 uniform 编码。
    assert len(dna) == 400


def test_nonce_variation_removes_leading_prefix():
    payload = bytes(range(64))
    model = UniformModel()
    seqs = []
    for image_id in range(6):
        frame = pack_frame(payload, image_id=image_id, width=32, height=32)
        codec = MVP2Codec(model, frame_len=len(frame), source_bytes=source_size(88))
        seqs.append(codec.encode_frame(frame, nonce=(image_id * 2654435761) & 0xFFFFFFFF))
    prefixes = {s[:16] for s in seqs}
    assert len(prefixes) == len(seqs)


def test_soft_constraint_no_dead_end_and_long_runs_possible():
    cfg = SoftConstraintConfig(runlength_bias={1: -0.1, 2: -0.2, 3: -0.3, 4: -0.4,
                                               5: 0.5, 6: 0.5}, hard_max_homopolymer=None)
    probs = {b: 0.25 for b in "ACGT"}
    out = adjust_probabilities(probs, "A" * 5, cfg)
    assert abs(sum(out.values()) - 1.0) < 1e-9
    assert all(v > 0 for v in out.values())
    assert out["A"] > out["C"]


def test_soft_constraint_relax_path():
    probs = {b: 0.25 for b in "ACGT"}
    strict = SoftConstraintConfig(banned_motifs=("AA",), allow_relax=False)
    with pytest.raises(DeadEndError):
        adjust_probabilities(probs, "AA", strict)
    relaxed = SoftConstraintConfig(banned_motifs=("AA",), allow_relax=True)
    out = adjust_probabilities(probs, "AA", relaxed)
    assert abs(sum(out.values()) - 1.0) < 1e-9


def test_runlength_bias_signs():
    import numpy as np
    seq = ("A" * 12 + "CGT") * 150
    n = len(seq) - 1
    prev = np.array(["ACGT".index(ch) for ch in seq[:-1]], dtype=np.int64)
    target = np.array(["ACGT".index(ch) for ch in seq[1:]], dtype=np.int64)
    run = np.ones(n, dtype=np.int64)
    for i in range(1, n):
        run[i] = run[i - 1] + 1 if seq[i] == seq[i - 1] else 1
    feats = {"prev": prev, "target": target, "run": run}
    probs = np.full((n, 4), 0.25)
    table = runlength_bias_from_stats(feats, probs, min_shrink_count=5.0)
    assert table[1] > 0


def _tiny_model():
    cfg = DNA_LMConfig(num_layers=1, hidden_size=8, num_attention_heads=1,
                       intermediate_size=16, context_length=16)
    model = DNA_LM(cfg)
    model.eval()
    return model


def test_collect_and_fit_composite_calibration():
    random.seed(0)
    seq = "".join(random.choice("ACGT") for _ in range(4000))
    model = _tiny_model()
    feats, probs = collect_model_probs(seq, model, sample_bases=256, window=16,
                                       batch_size=4, device="cpu", kmer_order=3)
    assert probs.shape[1] == 4
    assert abs(float(probs.sum(axis=1).mean()) - 1.0) < 1e-6
    cal = fit_composite_calibration(seq, model, sample_bases=256, window=16,
                                    batch_size=4, device="cpu", kmer_order=3,
                                    local_window=16)
    assert cal.metadata["sample_bases"] > 0
    blob = cal.to_dict()
    cal2 = CompositeCalibration.from_dict(blob)
    for ctx in ("", "A", "ACGT", "ACGTACGTAC"):
        assert cal.adjust([0.0, 0.0, 0.0, 0.0], ctx) == cal2.adjust([0.0, 0.0, 0.0, 0.0], ctx)


def test_calibrated_codec_is_bit_exact():
    random.seed(2)
    seq = "".join(random.choice("ACGT") for _ in range(3000))
    model = _tiny_model()
    cal = fit_composite_calibration(seq, model, sample_bases=128, window=16,
                                    batch_size=4, device="cpu", kmer_order=3,
                                    local_window=16)

    class Scorer:
        def __init__(self, m, c):
            self.m = m
            self.c = c
        def probabilities(self, context=""):
            with torch.no_grad():
                ids = [4 + "ACGT".index(ch) for ch in context[-16:]]
                if not ids:
                    logits = torch.zeros(9)
                else:
                    logits = self.m(torch.tensor([ids], dtype=torch.long))[0, -1]
            vals = [float(logits[4 + i]) for i in range(4)]
            vals = self.c.adjust(vals, context)
            mx = max(vals)
            ex = [pow(2.718281828459045, v - mx) for v in vals]
            s = sum(ex)
            return {b: e / s for b, e in zip("ACGT", ex)}

    cfg = SoftConstraintConfig(runlength_bias={1: -0.2, 2: -0.4, 3: -0.6})
    codec = StreamCodec(Scorer(model, cal), cfg, source_bytes=24)
    src = _source(24, seed=3)
    dna = codec.encode(src)
    assert codec.decode(dna) == src
    assert len(dna) > 0


def test_batched_roundtrip_self_consistent():
    from dna_mvp.protocol2 import BatchedStreamCodec
    random.seed(9)
    model = _tiny_model()
    cfg = SoftConstraintConfig(runlength_bias={1: -0.2, 2: -0.5})
    srcs = [_source(20, seed=i) for i in range(7)]
    codec = BatchedStreamCodec(model, calibration=None, constraint=cfg,
                               source_bytes=20, device="cpu", context_window=256)
    dnas = codec.encode(srcs)
    assert codec.decode(dnas) == srcs
    # 解码子集也必须可行
    assert codec.decode(dnas[:3]) == srcs[:3]


def test_batched_matches_single_codec():
    from dna_mvp.dna_lm import DNALMScorer
    from dna_mvp.protocol2 import BatchedStreamCodec
    random.seed(5)
    model = _tiny_model()
    cfg = SoftConstraintConfig(runlength_bias={1: -0.3, 2: -0.6, 3: -0.9})
    srcs = [_source(20, seed=i) for i in range(5)]
    single = StreamCodec(DNALMScorer(model, context_window=256, device="cpu"), cfg, source_bytes=20)
    expected = [single.encode(s) for s in srcs]
    batched = BatchedStreamCodec(model, constraint=cfg,
                                 source_bytes=20, device="cpu", context_window=256)
    assert batched.encode(srcs) == expected
    dec = StreamCodec(DNALMScorer(model, context_window=256, device="cpu"), cfg, source_bytes=20)
    assert [dec.decode(dna) for dna in expected] == srcs

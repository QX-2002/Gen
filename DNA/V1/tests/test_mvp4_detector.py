"""MVP4 Phase 1 detector 模块的 smoke tests（微型合成数据）。"""
from __future__ import annotations

import numpy as np
import torch

from dna_mvp.detector4 import (
    CharTransformer,
    Detector4Config,
    build_views,
    evaluate_views,
    grouped_split_compatible,
    length_only_probe,
    to_group_tuple,
    train_transformer_detector,
)

BASES = "ACGT"


def _seq(n: int, rng: np.random.Generator) -> str:
    return "".join(rng.choice(list(BASES)) for _ in range(n))


def test_build_views_keys_and_semantics():
    seq = _seq(300, np.random.default_rng(0))
    views = build_views(seq, block_len=112)
    required = ["full", "prefix_8", "prefix_32", "body_8", "body_32", "body_64",
                "body_128", "mask_025", "mask_050", "block_start", "block_end",
                "ecc", "data"]
    for key in required:
        assert key in views, key
    assert views["full"] == seq
    assert views["prefix_8"] == seq[:8]
    assert views["prefix_32"] == seq[:32]
    assert views["body_8"] == seq[8:]
    assert views["body_32"] == seq[32:]
    assert views["body_64"] == seq[64:]
    assert views["body_128"] == seq[128:]
    assert views["block_start"] == seq[:112]
    assert views["block_end"] == seq[-112:]
    assert views["ecc"] == seq[-64:]
    assert views["data"] == seq[:-64]
    span = int(round(0.25 * len(seq)))
    assert len(views["mask_025"]) == len(seq) - span
    assert len(views["mask_050"]) <= len(seq)

    no_block = build_views(seq)
    assert "ecc" not in no_block and "data" not in no_block
    assert no_block["block_start"] == seq[:112]
    assert no_block["block_end"] == seq[-112:]

    short = build_views("ACGT")
    assert short["body_128"] == ""
    assert short["prefix_32"] == "ACGT"


def test_char_transformer_forward_shapes_and_input_formats():
    model = CharTransformer(d_model=32, nhead=4, num_layers=2, dropout=0.1,
                            max_len=64)
    model.eval()
    x_b4l = torch.zeros(3, 4, 40)
    x_b4l[:, 0, :] = 1.0
    out = model(x_b4l)
    assert tuple(out.shape) == (3,)

    x_bl4 = x_b4l.transpose(1, 2).contiguous()
    out2 = model(x_bl4)
    assert tuple(out2.shape) == (3,)
    assert torch.isfinite(out2).all()

    idx = torch.zeros(2, 40, dtype=torch.long)
    out3 = model(idx)
    assert tuple(out3.shape) == (2,)


def test_to_group_tuple_and_split():
    assert to_group_tuple(["img", 3]) == ("img", 3)
    assert to_group_tuple(["cover", "chr21", 100]) == ("cover", "chr21", 100)
    assert to_group_tuple("abc") == "abc"
    groups = [("p", i) for i in range(4)] + [("n", i) for i in range(4)]
    labels = [1] * 4 + [0] * 4
    tr, va, te = grouped_split_compatible(groups, labels=labels, seed=0)
    assert len(tr) + len(va) + len(te) == 8
    assert len(set(labels[i] for i in te)) == 2


def test_length_only_probe():
    seqs = ["A" * 10, "A" * 20, "A" * 30, "A" * 40]
    labels = [0, 0, 1, 1]
    auc = length_only_probe(seqs, labels)
    assert 0.0 <= auc <= 1.0
    assert auc == 1.0
    assert length_only_probe(["AAAA"] * 4, labels) == 0.5


def test_evaluate_views_flat_metrics_and_meta():
    rng = np.random.default_rng(3)
    rows = ([{"seq": _seq(40, rng), "label": 1, "group": ["p", i]}
             for i in range(8)]
            + [{"seq": _seq(40, rng), "label": 0, "group": ["n", i]}
               for i in range(8)])
    cfg = Detector4Config(seed=1, device="cpu", k_values=(1, 2))
    out = evaluate_views(rows, views=["full", "prefix_8"], detectors=["kmer"],
                         config=cfg)
    for view in ("full", "prefix_8"):
        assert "_meta" in out[view]
        rec = out[view]["kmer"]
        assert np.isfinite(rec["test_auc"])
        assert len(rec["auc_ci95"]) == 2
        assert 0.0 <= rec["f1"] <= 1.0
        assert 0.0 <= rec["accuracy"] <= 1.0
        assert rec["n_test"] > 0
        assert rec["feature_dim"] > 0


def test_train_transformer_detector_tiny_returns_finite_metrics():
    rng = np.random.default_rng(0)
    pos = [_seq(48, rng) for _ in range(8)]
    neg = [_seq(48, rng) for _ in range(8)]
    groups = [("pos", i) for i in range(8)] + [("neg", i) for i in range(8)]
    cfg = Detector4Config(seed=1, transformer_epochs=2,
                          transformer_d_model=16, transformer_heads=2,
                          transformer_layers=1, transformer_batch_size=4,
                          device="cpu")
    model, report = train_transformer_detector(pos, neg, groups=groups, config=cfg)
    assert isinstance(model, CharTransformer)
    assert report["n_test"] > 0
    for split in ("train", "val", "test"):
        assert split in report
    for split in ("train", "test"):
        block = report[split]
        assert np.isfinite(block["auc"])
        assert np.isfinite(block["f1"])
        assert len(block["auc_ci95"]) == 2

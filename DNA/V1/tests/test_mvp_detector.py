import random

import numpy as np
import torch

from dna_mvp.detector import (CharCNN, classification_metrics, feature_matrix,
                              grouped_split, kmer_features, train_kmer_detector)


def _random_dna(length, rng, bias="ACGT"):
    return "".join(rng.choice(bias) for _ in range(length))


def test_grouped_split_has_no_group_leak():
    groups = [("img", i // 3) for i in range(30)] + [("neg", i // 10) for i in range(30)]
    train, val, test = grouped_split(groups, seed=0, test_fraction=0.3, val_fraction=0.2)
    sets = [set(groups[i] for i in part) for part in (train, val, test)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(train) + len(val) + len(test) == len(groups)


def test_kmer_features_fixed_dimension():
    feats = kmer_features("ACGT" * 50, (1, 2))
    assert feats.ndim == 1 and feats.shape[0] == 4 + 16 + 6
    matrix = feature_matrix(["ACGT" * 30, "TGCA" * 30], (1, 2))
    assert matrix.shape == (2, 26)


def test_classification_metrics_range():
    y = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.6, 0.9]
    metrics = classification_metrics(y, scores)
    assert 0.0 <= metrics["auc"] <= 1.0
    assert 0.0 <= metrics["max_auc"] <= 1.0
    assert metrics["tp"] == 2 and metrics["tn"] == 2


def test_kmer_detector_smoke():
    rng = random.Random(0)
    positives = [_random_dna(120, rng, "ACGT") for _ in range(20)]
    negatives = [_random_dna(120, rng, "CAGT") for _ in range(20)]
    groups = [("pos", i // 4) for i in range(20)] + [("neg", i // 4) for i in range(20)]
    model, report = train_kmer_detector(positives, negatives, groups=groups)
    assert "test" in report and 0.0 <= report["test"]["auc"] <= 1.0
    assert report["n_pos"] == 20 and report["n_neg"] == 20


def test_char_cnn_forward_shape():
    cnn = CharCNN()
    out = cnn(torch.rand(3, 4, 128))
    assert out.shape == (3,)

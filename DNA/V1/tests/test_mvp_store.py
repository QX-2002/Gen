from pathlib import Path

import numpy as np
import pytest
import torch

from dna_mvp.baselines import UniformModel
from dna_mvp.codec import DNADecoder, DNAEncoder
from dna_mvp.contig_store import (CODE_TO_ID, ContigStore, MemmapWindowDataset,
                                  build_contig_store, codes_to_text)

FASTA = (">chr1\n" + "ACGTacgtNN" + "\n"
         ">chr21\n" + "TTTTGGGG" + "\n"
         ">chr22\n" + "CCCCAAAA" + "\n"
         ">chrM\n" + "GGGG" + "\n")


@pytest.fixture()
def store(tmp_path):
    path = tmp_path / "toy.fa"
    path.write_text(FASTA, encoding="utf-8")
    build_contig_store(path, tmp_path / "store")
    return ContigStore(tmp_path / "store")


def test_store_codes_lengths_and_splits(store):
    assert store.length("chr1") == 10
    assert list(store.open("chr1")) == [0, 1, 2, 3, 0, 1, 2, 3, 4, 4]
    assert store.split_names("train") == ["chr1"]
    assert store.split_names("val") == ["chr21"]
    assert store.split_names("test") == ["chr22"]
    assert store.total_bases("train") == 10


def test_memmap_dataset_windows_and_labels(store):
    dataset = MemmapWindowDataset(store, "train", window=4)
    assert len(dataset) == 2
    inputs, labels = dataset[0]
    assert inputs.tolist() == [4, 5, 6, 7]
    assert labels.tolist() == [5, 6, 7, 4]
    # 损失中会忽略 UNK（code 4）目标。
    _, labels2 = dataset[1]
    assert -100 in labels2.tolist()
    val = MemmapWindowDataset(store, "val", window=4)
    assert len(val) == 1


def test_codes_to_text():
    import numpy as np
    codes = np.array([0, 1, 2, 3, 4], dtype=np.uint8)
    assert codes_to_text(codes) == "ACGTN"


def test_portable_total_roundtrip():
    payload = bytes(range(32))
    for total in (65536, 4096, 1024):
        dna = DNAEncoder(UniformModel(), None, total).encode(payload)
        assert DNADecoder(UniformModel(), None, total).decode(dna) == payload

from pathlib import Path

import pytest
import torch

from dna_mvp.genome_manifest import (assign_splits, build_manifest, iter_contig_records,
                                     stream_contig_sequence)
from dna_mvp.dna_dataset import DNAWindowDataset, WindowConfig, load_split_sequences, window_starts

FASTA = (">chr1\n" + "ACGT" * 10 + "\n"
         ">chr21\n" + "TTTT" * 10 + "\n"
         ">chr22\n" + "GGGG" * 10 + "\n"
         ">chrM\n" + "CCCC" * 10 + "\n")


@pytest.fixture()
def fasta_file(tmp_path):
    path = tmp_path / "toy.fa"
    path.write_text(FASTA, encoding="utf-8")
    return path


def test_contig_records_and_splits(fasta_file):
    records = list(iter_contig_records(fasta_file))
    names = [r["raw_name"] for r in records]
    assert names == ["chr1", "chr21", "chr22", "chrM"]
    splits = assign_splits(records)
    assert splits["train"] == ["chr1"]
    assert splits["val"] == ["chr21"]
    assert splits["test"] == ["chr22"]
    assert splits["excluded"] == ["chrM"]


def test_stream_contig_sequence(fasta_file):
    assert stream_contig_sequence(fasta_file, "chr21") == "T" * 40
    assert stream_contig_sequence(fasta_file, "chr1", max_bases=5) == "ACGTA"
    with pytest.raises(KeyError):
        stream_contig_sequence(fasta_file, "chrX")


def test_manifest_has_no_cross_split_overlap(fasta_file):
    manifest = build_manifest(fasta_file, max_bases_per_contig=None)
    sets = {k: set(manifest["splits"][k]) for k in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])


def test_windows_do_not_cross_contigs(fasta_file):
    sequences, stats = load_split_sequences(fasta_file, ["chr1", "chr21"])
    dataset = DNAWindowDataset(sequences, window=3, stride=3)
    assert len(dataset) > 0
    for i in range(len(dataset)):
        inputs, labels = dataset[i]
        assert inputs.numel() == 3 and labels.numel() == 3
        assert torch.equal(inputs[1:], labels[:-1])
    assert window_starts(5, 2, 2) == [0, 2]

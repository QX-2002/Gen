import math

from dna_mvp.metrics import (cpg_observed_expected, gc_content, homopolymer_distribution,
                             homopolymer_jsd, jsd, kmer_jsd, low_complexity_fraction,
                             naturalness_report, window_gc)


def test_gc_and_kmer():
    assert gc_content("ACGT") == 0.5
    assert gc_content("AAAA") == 0.0
    assert kmer_jsd("ACGT" * 50, "ACGT" * 50, 2) == 0.0
    assert jsd({"A": 1}, {"A": 1}) == 0.0
    assert jsd({"A": 1}, {"C": 1}) > 0.5


def test_cpg_and_homopolymer():
    assert math.isnan(cpg_observed_expected("AAAA"))
    assert cpg_observed_expected("CGCG") > 1.0
    dist = homopolymer_distribution("AAACGT")
    assert dist[3] > 0
    assert homopolymer_jsd("AAAA", "AAAA") == 0.0


def test_low_complexity_and_window_gc():
    assert low_complexity_fraction("ATAT" * 10) > 0.5
    assert len(window_gc("ACGT" * 512, window=512)) == 4


def test_naturalness_report_keys():
    report = naturalness_report("ACGT" * 100, "ACGT" * 100, k_values=(1, 2))
    assert report["gc_generated"] == report["gc_reference"]
    assert report["kmer_jsd"]["1"] == 0.0
    assert "homopolymer_jsd" in report

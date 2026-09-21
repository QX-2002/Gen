#!/usr/bin/env python
"""针对每个生成数据集的 MVP5-G-P naturalness panel。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dna_mvp.mvp5g_pipeline import load_reference_text  # noqa: E402
from mvp5g_summarize import naturalness_for_dataset  # noqa: E402


def find_datasets(root: Path, explicit):
    if explicit:
        return [Path(p) for p in explicit]
    out = []
    for p in sorted(root.rglob("sequences.jsonl")):
        out.append(p.parent)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts/mvp5g_p")
    ap.add_argument("--dirs", nargs="*", default=[])
    ap.add_argument("--reference-contig", default="chr22")
    ap.add_argument("--max-seqs", type=int, default=400)
    args = ap.parse_args()
    ref = load_reference_text(args.reference_contig)
    dirs = find_datasets(Path(args.root), args.dirs)
    table = {}
    for d in dirs:
        rep = naturalness_for_dataset(d, ref, max_seqs=args.max_seqs)
        if not rep:
            continue
        (d / "naturalness.json").write_text(json.dumps(rep, indent=2, default=str))
        table[str(d)] = rep
        print("%-60s GC=%.4f CpG=%.3f k6=%.4f k8=%.4f std=%.4f" % (
            str(d), rep.get("gc_generated", float("nan")),
            rep.get("cpg_oe_generated", float("nan")),
            (rep.get("kmer_jsd") or {}).get("6", float("nan")),
            (rep.get("kmer_jsd") or {}).get("8", float("nan")),
            rep.get("local_gc_std_500", float("nan"))), flush=True)
    out = Path(args.root) / "naturalness" / "naturalness_all.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=2, default=str))
    print("wrote", out, "datasets", len(table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

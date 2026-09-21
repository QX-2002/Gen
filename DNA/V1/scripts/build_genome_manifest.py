import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""构建确定性的 contig 级 T2T manifest，并限制扫描范围。"""
import argparse
import json
from pathlib import Path

import yaml

from dna_mvp.genome_manifest import build_manifest, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mvp_data.yaml")
    parser.add_argument("--fasta", default=None)
    parser.add_argument("--max-bases-per-contig", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    fasta = args.fasta or cfg["fasta"]
    cap = args.max_bases_per_contig
    if cap is None:
        cap = int(cfg.get("smoke_max_bases_per_contig", 400000))
    output = args.output or cfg.get("manifest", "artifacts/manifests/genome_manifest_mvp.json")
    manifest = build_manifest(fasta, max_bases_per_contig=cap,
                              val_names=cfg.get("val_contigs", ["chr21"]),
                              test_names=cfg.get("test_contigs", ["chr22"]),
                              exclude_names=cfg.get("exclude_contigs", ["chrM"]),
                              note=args.note or ("max_bases_per_contig=%d" % cap))
    write_manifest(manifest, output)
    summary = {"output": output, "total_scanned_bases": manifest["total_scanned_bases"],
               "splits": manifest["splits"],
               "contigs": [{"name": r["raw_name"], "length": r["length"], "split": r["split"]}
                           for r in manifest["contigs"]]}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

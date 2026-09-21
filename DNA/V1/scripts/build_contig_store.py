import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""将 T2T FASTA 一次性转换为按 contig 划分的 token 文件。"""
import argparse
import json
from pathlib import Path

import yaml

from dna_mvp.contig_store import build_contig_store


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mvp_data.yaml")
    parser.add_argument("--fasta", default=None)
    parser.add_argument("--out-dir", default="artifacts/data/t2t")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    manifest = build_contig_store(args.fasta or cfg["fasta"], args.out_dir,
                                  val_names=cfg.get("val_contigs", ["chr21"]),
                                  test_names=cfg.get("test_contigs", ["chr22"]),
                                  exclude_names=cfg.get("exclude_contigs", ["chrM"]))
    summary = {"out_dir": args.out_dir, "total_bases": manifest["total_bases"],
               "splits": {k: len(v) for k, v in manifest["splits"].items()},
               "train_bases": sum(manifest["contigs"][n]["length"] for n in manifest["splits"]["train"]),
               "val_bases": sum(manifest["contigs"][n]["length"] for n in manifest["splits"]["val"]),
               "test_bases": sum(manifest["contigs"][n]["length"] for n in manifest["splits"]["test"])}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

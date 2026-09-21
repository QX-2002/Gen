import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""报告独立 MVP 的环境、数据与 manifest 状态。"""
import argparse
import json
import platform
import sys
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mvp_data.yaml")
    parser.add_argument("--output", default="artifacts/manifests/data_inspection.json")
    parser.add_argument("--scan-fasta", action="store_true", help="scan contig headers from the 3 GB FASTA")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    import numpy
    import torch
    from dna_mvp.cifar import CIFAR_DIR, verify_dataset
    from dna_mvp.genome_manifest import iter_contig_records

    info = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
    }
    cifar_dir = Path(cfg.get("cifar_dir", CIFAR_DIR))
    info["cifar"] = verify_dataset(cifar_dir) if cifar_dir.exists() else {"error": "missing"}
    fasta = Path(cfg["fasta"])
    info["fasta"] = {"path": str(fasta), "exists": fasta.is_file(),
                     "size_bytes": fasta.stat().st_size if fasta.is_file() else None}
    if args.scan_fasta and fasta.is_file():
        records = list(iter_contig_records(fasta, max_bases_per_contig=int(cfg.get("smoke_max_bases_per_contig", 400000))))
        info["fasta"]["contigs"] = [{"name": r["raw_name"], "length": r["length"], "truncated": r["truncated"]} for r in records]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2)[:4000])
    print("wrote", out)


if __name__ == "__main__":
    main()

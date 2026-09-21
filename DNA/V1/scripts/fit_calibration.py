import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""为 DNA LM 拟合仅基于验证集的二核苷酸校准。"""
import argparse
import json
from pathlib import Path

import yaml

from dna_mvp.calibration import fit_dinucleotide_bias
from dna_mvp.dna_lm import DNA_LM
from dna_mvp.genome_manifest import load_manifest, stream_contig_sequence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dna_lm_mvp.yaml")
    parser.add_argument("--data-config", default="configs/mvp_data.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--store", default=None, help="token store for fast sequence access")
    parser.add_argument("--split", default="train")
    parser.add_argument("--bases", type=int, default=2_000_000)
    parser.add_argument("--sample-bases", type=int, default=200_000)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="artifacts/calibration/dinuc_mvp.json")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load(Path(args.data_config).read_text(encoding="utf-8"))
    checkpoint = args.checkpoint or str(Path(cfg["training"]["out_dir"]) / "latest.pt")
    model = DNA_LM.load_checkpoint(checkpoint, map_location="cpu").to(args.device).eval()
    if args.store:
        from dna_mvp.contig_store import ContigStore, codes_to_text
        store = ContigStore(args.store)
        parts, total = [], 0
        for name in store.split_names(args.split):
            if total >= args.bases:
                break
            arr = store.open(name)
            take = min(len(arr), args.bases - total)
            parts.append(codes_to_text(arr[:take]))
            total += take
        sequence = "".join(parts)
    else:
        manifest = load_manifest(data_cfg.get("manifest", "artifacts/manifests/genome_manifest_mvp.json"))
        parts, total = [], 0
        for name in manifest["splits"].get(args.split, []):
            if total >= args.bases:
                break
            seq = stream_contig_sequence(data_cfg["fasta"], name, max_bases=args.bases - total)
            parts.append(seq)
            total += len(seq)
        sequence = "".join(parts)
    bias = fit_dinucleotide_bias(sequence, model, sample_bases=args.sample_bases,
                                 window=args.window, batch_size=args.batch_size,
                                 device=args.device)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    bias.save(out)
    print(json.dumps({"checkpoint": checkpoint, "split": args.split, "bases": len(sequence),
                      "output": str(out), "metadata": bias.metadata()}, indent=2))


if __name__ == "__main__":
    main()

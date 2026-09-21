import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""在留出（held-out）contig 上评估独立的因果 DNA LM。"""
import argparse
import json
from pathlib import Path

import yaml

from dna_mvp.dna_lm import DNA_LM
from dna_mvp.genome_manifest import load_manifest, stream_contig_sequence
from dna_mvp.scoring import sequence_next_base_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dna_lm_mvp.yaml")
    parser.add_argument("--data-config", default="configs/mvp_data.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="val", choices=["val", "test", "all"])
    parser.add_argument("--store", default=None, help="token store for fast full-split evaluation")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-bases", type=int, default=1_000_000)
    parser.add_argument("--window", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default="artifacts/eval/dna_lm_mvp_validation.json")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load(Path(args.data_config).read_text(encoding="utf-8"))
    checkpoint = args.checkpoint or str(Path(cfg["training"]["out_dir"]) / "latest.pt")
    model = DNA_LM.load_checkpoint(checkpoint, map_location="cpu")
    device = args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    model.to(device).eval()

    splits = ["val", "test"] if args.split == "all" else [args.split]
    report = {"checkpoint": checkpoint, "device": device, "window": args.window,
              "parameters": model.parameter_count(), "per_contig": {}}
    totals = {"loss": 0.0, "tokens": 0, "correct": 0}
    if args.store:
        from dna_mvp.contig_store import ContigStore, MemmapWindowDataset
        from dna_mvp.scoring import evaluate_model
        store = ContigStore(args.store)
        report["store"] = args.store
        for split in splits:
            if not store.split_names(split):
                continue
            dataset = MemmapWindowDataset(store, split, window=args.window)
            stats = evaluate_model(model, dataset, batch_size=args.batch_size,
                                   device=device, limit_batches=args.max_batches)
            report["per_contig"][split] = stats
            totals["loss"] += stats["ce_nats"] * stats["tokens"]
            totals["tokens"] += stats["tokens"]
            totals["correct"] += stats["accuracy"] * stats["tokens"]
    else:
        manifest = load_manifest(data_cfg.get("manifest", "artifacts/manifests/genome_manifest_mvp.json"))
        for split in splits:
            for name in manifest["splits"].get(split, []):
                seq = stream_contig_sequence(data_cfg["fasta"], name, max_bases=args.max_bases)
                if len(seq) < args.window + 1:
                    continue
                stats = sequence_next_base_stats(model, seq, window=args.window,
                                                 batch_size=args.batch_size, device=device)
                report["per_contig"][name] = stats
                totals["loss"] += stats["ce_nats"] * stats["tokens"]
                totals["tokens"] += stats["tokens"]
                totals["correct"] += stats["accuracy"] * stats["tokens"]
    if totals["tokens"]:
        mean = totals["loss"] / totals["tokens"]
        report["overall"] = {"ce_nats": mean, "nll_nats": mean,
                             "ppl": float(__import__("math").exp(min(mean, 50.0))),
                             "accuracy": totals["correct"] / totals["tokens"],
                             "bits_per_base": mean / float(__import__("math").log(2.0)),
                             "tokens": totals["tokens"]}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2)[:4000])
    print("wrote", out)


if __name__ == "__main__":
    main()

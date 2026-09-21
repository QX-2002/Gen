import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""在 CIFAR 开发图像上运行 MVP baselines/ablations。"""
import argparse
import json
from pathlib import Path

import yaml

from dna_mvp.cifar import load_image_gray
from dna_mvp.constraints import ConstraintConfig
from dna_mvp.experiment import ALL_MODELS, ProbabilityModelFactory, run_image, save_dna_fasta
from dna_mvp.genome_manifest import load_manifest, stream_contig_sequence
from dna_mvp.metrics import naturalness_report
from dna_mvp.vqvae import VQVAE

def load_markov_sequence(data_cfg, bases=2_000_000):
    from dna_mvp.genome_manifest import load_manifest, stream_contig_sequence
    manifest = load_manifest(data_cfg.get("manifest", "artifacts/manifests/genome_manifest_mvp.json"))
    parts = []
    total = 0
    for name in manifest["splits"].get("train", []):
        if total >= bases:
            break
        seq = stream_contig_sequence(data_cfg["fasta"], name, max_bases=bases - total)
        parts.append(seq)
        total += len(seq)
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mvp_experiment.yaml")
    parser.add_argument("--data-config", default="configs/mvp_data.yaml")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--n-images", type=int, default=None)
    parser.add_argument("--image-ids", nargs="*", type=int, default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--vq-checkpoint", default=None)
    parser.add_argument("--lm-checkpoint", default=None)
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--markov-bases", type=int, default=2_000_000)
    parser.add_argument("--ecc-parity", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--measure-ideal", action="store_true")
    parser.add_argument("--reference-bases", type=int, default=None)
    parser.add_argument("--store", default=None, help="token store for reference windows")
    parser.add_argument("--context-window", type=int, default=None)
    parser.add_argument("--no-constraints", action="store_true")
    parser.add_argument("--probability-total", type=int, default=None)
    parser.add_argument("--label", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load(Path(args.data_config).read_text(encoding="utf-8"))
    split = args.split or cfg["image"].get("split", "test")
    models = args.models or cfg.get("models", list(ALL_MODELS))
    for model in models:
        if model not in ALL_MODELS:
            raise SystemExit("unknown model spec: " + model)
    image_ids = args.image_ids or cfg["image"].get("image_ids", list(range(10)))
    if args.n_images is not None:
        image_ids = image_ids[:args.n_images]
    out_dir = Path(args.out_dir or cfg.get("out_dir", "artifacts/experiments/mvp_smoke"))
    out_dir.mkdir(parents=True, exist_ok=True)

    vq_path = Path(args.vq_checkpoint or cfg["vqvae_checkpoint"])
    model_vq = VQVAE.load_checkpoint(vq_path, map_location="cpu") if vq_path.exists() else VQVAE()
    model_vq.eval()

    markov_sequence = None
    if any(m in ("markov6_range", "markov8_range") for m in models):
        markov_sequence = load_markov_sequence(data_cfg, args.markov_bases)
    lm_checkpoint = args.lm_checkpoint or cfg.get("lm_checkpoint")
    calibration = None
    cal_path = Path(args.calibration or cfg.get("calibration", ""))
    if "calibrated_dna_lm_range" in models and cal_path.exists():
        from dna_mvp.calibration import DinucleotideBias
        calibration = DinucleotideBias.load(cal_path)

    constraint_kwargs = dict(cfg["codec"]["constraints"])
    if args.no_constraints:
        constraint_kwargs = {"max_homopolymer": None, "banned_motifs": (), "gc_min": None, "gc_max": None}
    constraints = ConstraintConfig(**constraint_kwargs)
    ecc_parity = cfg.get("ecc_parity", 0) if args.ecc_parity is None else args.ecc_parity
    probability_total = args.probability_total or int(cfg["codec"].get("probability_total", 65536))

    reference_bases = args.reference_bases or int(cfg.get("data", {}).get("reference_bases", 2_000_000))
    if args.store:
        from dna_mvp.contig_store import ContigStore, codes_to_text
        store = ContigStore(args.store)
        reference_parts, ref_total = [], 0
        for contig in store.split_names("test"):
            if ref_total >= reference_bases:
                break
            arr = store.open(contig)
            take = min(len(arr), reference_bases - ref_total)
            reference_parts.append(codes_to_text(arr[:take]))
            ref_total += take
        reference = "".join(reference_parts)
    else:
        manifest = load_manifest(data_cfg.get("manifest", "artifacts/manifests/genome_manifest_mvp.json"))
        reference_parts, ref_total = [], 0
        for contig in manifest["splits"].get("test", []):
            if ref_total >= reference_bases:
                break
            seq = stream_contig_sequence(data_cfg["fasta"], contig, max_bases=reference_bases - ref_total)
            reference_parts.append(seq)
            ref_total += len(seq)
        reference = "".join(reference_parts)

    summary = {"split": split, "image_ids": image_ids, "ecc_parity": ecc_parity,
               "constraints": constraint_kwargs, "label": args.label,
               "context_window": args.context_window or 2048,
               "probability_total": probability_total, "models": {}}
    results_path = out_dir / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as fh:
        for model in models:
            factory = None
            if model != "fixed_2bit_uniform":
                factory = ProbabilityModelFactory(model, lm_checkpoint=lm_checkpoint,
                                                  calibration=calibration if model == "calibrated_dna_lm_range" else None,
                                                  markov_sequence=markov_sequence, device=args.device,
                                                  context_window=args.context_window or 2048)
            per_image = []
            combined = []
            for image_id in image_ids:
                gray = load_image_gray(split, image_id)
                result, dna = run_image(model_vq, gray, image_id, model, factory,
                                        constraints=constraints, ecc_parity=ecc_parity,
                                        measure_ideal=args.measure_ideal,
                                        total=probability_total)
                combined.append(dna)
                record = result.to_dict()
                record["model"] = model
                per_image.append(record)
                fh.write(json.dumps(record, sort_keys=True) + "\n")
                print(model, image_id, "dna", len(dna), "bpnt", round(record["bits_per_nt_frame"], 4),
                      "latent_exact", record["latent_exact"])
            generated = "".join(combined)
            save_dna_fasta(out_dir / ("%s.fasta" % model), generated, model)
            exact = sum(1 for r in per_image if r["latent_exact"])
            summary["models"][model] = {
                "images": len(per_image),
                "latent_exact_rate": exact / len(per_image) if per_image else 0.0,
                "mean_dna_length": sum(r["dna_length"] for r in per_image) / len(per_image),
                "mean_bits_per_nt_frame": sum(r["bits_per_nt_frame"] for r in per_image) / len(per_image),
                "mean_bits_per_nt_latent": sum(r["bits_per_nt_latent"] for r in per_image) / len(per_image),
                "mean_encode_seconds": sum(r["encode_seconds"] for r in per_image) / len(per_image),
                "mean_ideal_bits_per_nt": (
                    sum(r["ideal_bits_per_nt"] for r in per_image) / len(ideal_values)
                    if (ideal_values := [r["ideal_bits_per_nt"] for r in per_image
                                         if r["ideal_bits_per_nt"] == r["ideal_bits_per_nt"]]) else None),
                "factory": None if factory is None else factory.metadata(),
                "naturalness": naturalness_report(generated, reference) if reference else None,
            }
    summary["reference_bases"] = len(reference)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({m: {k: v for k, v in s.items() if k != "naturalness" and k != "factory"}
                      for m, s in summary["models"].items()}, indent=2))
    print("wrote", out_dir / "summary.json")


if __name__ == "__main__":
    main()

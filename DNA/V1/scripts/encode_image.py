import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""将一张 CIFAR 灰度图像编码为逻辑 DNA（MVP pipeline，step 7）。"""
import argparse
import json
from pathlib import Path

import torch
import yaml

from dna_mvp.cifar import load_image_gray
from dna_mvp.constraints import ConstraintConfig
from dna_mvp.experiment import ProbabilityModelFactory, run_image, save_dna_fasta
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
    parser.add_argument("--image-id", type=int, default=0)
    parser.add_argument("--split", default=None)
    parser.add_argument("--model", default="dna_lm_range")
    parser.add_argument("--vq-checkpoint", default=None)
    parser.add_argument("--lm-checkpoint", default=None)
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--markov-bases", type=int, default=2_000_000)
    parser.add_argument("--ecc-parity", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--measure-ideal", action="store_true")
    parser.add_argument("--probability-total", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load(Path(args.data_config).read_text(encoding="utf-8"))
    split = args.split or cfg["image"].get("split", "test")
    out_dir = Path(args.out_dir or cfg.get("out_dir", "artifacts/experiments/mvp_smoke"))
    out_dir.mkdir(parents=True, exist_ok=True)

    vq_path = Path(args.vq_checkpoint or cfg["vqvae_checkpoint"])
    model_vq = VQVAE.load_checkpoint(vq_path, map_location="cpu") if vq_path.exists() else VQVAE()
    model_vq.eval()
    gray = load_image_gray(split, args.image_id)

    markov_sequence = None
    if args.model in ("markov6_range", "markov8_range"):
        markov_sequence = load_markov_sequence(data_cfg, args.markov_bases)
    lm_checkpoint = args.lm_checkpoint or cfg.get("lm_checkpoint")
    calibration = None
    cal_path = Path(args.calibration or cfg.get("calibration", ""))
    if args.model == "calibrated_dna_lm_range":
        if not cal_path.exists():
            raise SystemExit("calibration file not found: " + str(cal_path))
        from dna_mvp.calibration import DinucleotideBias
        calibration = DinucleotideBias.load(cal_path)
    factory = None
    if args.model != "fixed_2bit_uniform":
        factory = ProbabilityModelFactory(args.model, lm_checkpoint=lm_checkpoint,
                                          calibration=calibration, markov_sequence=markov_sequence,
                                          device=args.device)
    constraints = ConstraintConfig(**{k: v for k, v in cfg["codec"]["constraints"].items()})
    ecc_parity = cfg.get("ecc_parity", 0) if args.ecc_parity is None else args.ecc_parity
    probability_total = args.probability_total or int(cfg["codec"].get("probability_total", 65536))
    result, dna = run_image(model_vq, gray, args.image_id, args.model, factory,
                            constraints=constraints, ecc_parity=ecc_parity,
                            measure_ideal=args.measure_ideal, total=probability_total)
    stem = "img%d_%s" % (args.image_id, args.model)
    fasta = save_dna_fasta(out_dir / (stem + ".fasta"), dna, stem)
    payload = result.to_dict()
    payload.update({"split": split, "fasta": str(fasta), "ecc_parity": ecc_parity,
                    "factory": None if factory is None else factory.metadata()})
    (out_dir / (stem + ".json")).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("image_id", "model_spec", "dna_length", "frame_bytes",
                                              "bits_per_nt_frame", "bits_per_nt_latent", "latent_exact",
                                              "ideal_bits_per_nt", "fasta")}, indent=2))


if __name__ == "__main__":
    main()

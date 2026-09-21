import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""将逻辑 DNA 解码回 VQ-VAE 灰度图像。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from dna_mvp.cifar import load_image_gray
from dna_mvp.constraints import ConstraintConfig
from dna_mvp.experiment import ProbabilityModelFactory, decode_latent, parse_frame_indices, read_dna_fasta
from dna_mvp.metrics import gc_content
from dna_mvp.vqvae import VQVAE


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * float(np.log10(255.0 ** 2 / mse))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="DNA FASTA produced by encode_image.py")
    parser.add_argument("--config", default="configs/mvp_experiment.yaml")
    parser.add_argument("--data-config", default="configs/mvp_data.yaml")
    parser.add_argument("--model", default="dna_lm_range")
    parser.add_argument("--vq-checkpoint", default=None)
    parser.add_argument("--lm-checkpoint", default=None)
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--markov-bases", type=int, default=2_000_000)
    parser.add_argument("--ecc-parity", type=int, default=0)
    parser.add_argument("--probability-total", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--reference-split", default="test")
    parser.add_argument("--reference-image-id", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load(Path(args.data_config).read_text(encoding="utf-8"))
    name, dna = read_dna_fasta(args.input)
    markov_sequence = None
    if args.model in ("markov6_range", "markov8_range"):
        from dna_mvp.genome_manifest import load_manifest, stream_contig_sequence
        manifest = load_manifest(data_cfg.get("manifest", "artifacts/manifests/genome_manifest_mvp.json"))
        parts, total = [], 0
        for contig in manifest["splits"].get("train", []):
            if total >= args.markov_bases:
                break
            seq = stream_contig_sequence(data_cfg["fasta"], contig, max_bases=args.markov_bases - total)
            parts.append(seq)
            total += len(seq)
        markov_sequence = "".join(parts)
    lm_checkpoint = args.lm_checkpoint or cfg.get("lm_checkpoint")
    calibration = None
    cal_path = Path(args.calibration or cfg.get("calibration", ""))
    if args.model == "calibrated_dna_lm_range" and cal_path.exists():
        from dna_mvp.calibration import DinucleotideBias
        calibration = DinucleotideBias.load(cal_path)
    factory = None
    if args.model != "fixed_2bit_uniform":
        factory = ProbabilityModelFactory(args.model, lm_checkpoint=lm_checkpoint,
                                          calibration=calibration, markov_sequence=markov_sequence,
                                          device=args.device)
    from dna_mvp.experiment import decode_payload
    constraints = ConstraintConfig(**cfg["codec"]["constraints"])
    probability_total = args.probability_total or int(cfg["codec"].get("probability_total", 65536))
    frame_bytes = decode_payload(dna, args.model, factory, constraints, probability_total)
    frame, indices = parse_frame_indices(frame_bytes, ecc_parity=args.ecc_parity)

    vq_path = Path(args.vq_checkpoint or cfg["vqvae_checkpoint"])
    model_vq = VQVAE.load_checkpoint(vq_path, map_location="cpu") if vq_path.exists() else VQVAE()
    gray = decode_latent(model_vq, indices)
    out_png = Path(args.output or (Path(args.input).with_suffix(".png")))
    from PIL import Image
    Image.fromarray(gray, mode="L").save(out_png)
    report = {"input": args.input, "name": name, "model": args.model, "dna_length": len(dna),
              "gc_content": gc_content(dna), "payload_bytes": len(frame.payload),
              "image_id": frame.image_id, "latent_shape": list(indices.shape),
              "output_png": str(out_png)}
    if args.reference_image_id is not None:
        ref = load_image_gray(args.reference_split, args.reference_image_id)
        report["reference_image_id"] = args.reference_image_id
        report["psnr_vs_original_gray"] = psnr(ref, gray)
        report["mse_vs_original_gray"] = float(np.mean((ref.astype(np.float64) - gray.astype(np.float64)) ** 2))
    out_json = Path(args.output_json or Path(args.input).with_suffix(".decode.json"))
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

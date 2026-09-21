import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""训练 real-vs-encoded DNA detector，采用 group-disjoint、class-stratified 划分。"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from dna_mvp.cifar import load_image_gray
from dna_mvp.constraints import ConstraintConfig
from dna_mvp.detector import (DetectorConfig, grouped_split, train_cnn_detector,
                              train_kmer_detector, train_mlp_detector)
from dna_mvp.experiment import (ProbabilityModelFactory, build_frame_bytes, encode_latent,
                                encode_payload)
from dna_mvp.genome_manifest import stream_contig_sequence
from dna_mvp.metrics import gc_content
from dna_mvp.vqvae import VQVAE


def positive_dna(model_vq, gray, image_id, variant, model, factory, constraints, ecc_parity):
    indices = encode_latent(model_vq, gray)
    frame = build_frame_bytes(indices, image_id=image_id * 1000 + variant, ecc_parity=ecc_parity)
    return encode_payload(frame, model, factory, constraints)


def load_dataset_file(path):
    sequences, labels, groups = [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sequences.append(row["seq"])
        labels.append(int(row["label"]))
        groups.append(tuple(row["group"]))
    return sequences, labels, groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/detector.yaml")
    parser.add_argument("--experiment-config", default="configs/mvp_experiment.yaml")
    parser.add_argument("--data-config", default="configs/mvp_data.yaml")
    parser.add_argument("--n-images", type=int, default=None)
    parser.add_argument("--n-variants", type=int, default=None)
    parser.add_argument("--model", default="dna_lm_range")
    parser.add_argument("--vq-checkpoint", default=None)
    parser.add_argument("--lm-checkpoint", default=None)
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--detectors", nargs="*", default=["kmer", "mlp", "cnn"])
    parser.add_argument("--reuse-dataset", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load(Path(args.experiment_config).read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load(Path(args.data_config).read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    n_images = args.n_images or int(cfg.get("n_images", 10))
    n_variants = args.n_variants or int(cfg.get("n_variants", 6))
    out_dir = Path(args.out_dir or cfg.get("out_dir", "artifacts/detectors/mvp_smoke"))
    out_dir.mkdir(parents=True, exist_ok=True)
    det_cfg = DetectorConfig(k_values=tuple(cfg.get("k_values", [1, 2, 3, 4])),
                             test_fraction=float(cfg.get("test_fraction", 0.3)),
                             val_fraction=float(cfg.get("val_fraction", 0.2)),
                             seed=seed, cnn_length=int(cfg.get("cnn_length", 768)),
                             cnn_epochs=int(cfg.get("cnn_epochs", 15)),
                             cnn_batch_size=int(cfg.get("cnn_batch_size", 16)),
                             cnn_lr=float(cfg.get("cnn_lr", 1e-3)), device=args.device)
    dataset_path = out_dir / "dataset.jsonl"

    if args.reuse_dataset and dataset_path.exists():
        sequences, labels, groups = load_dataset_file(dataset_path)
        positives = [s for s, lab in zip(sequences, labels) if lab == 1]
        negatives = [s for s, lab in zip(sequences, labels) if lab == 0]
        target_len = int(np.median([len(s) for s in positives])) if positives else 0
    else:
        vq_path = Path(args.vq_checkpoint or exp_cfg["vqvae_checkpoint"])
        model_vq = VQVAE.load_checkpoint(vq_path, map_location="cpu") if vq_path.exists() else VQVAE()
        model_vq.eval()
        calibration = None
        cal_path = Path(args.calibration or exp_cfg.get("calibration", ""))
        if args.model == "calibrated_dna_lm_range" and cal_path.exists():
            from dna_mvp.calibration import DinucleotideBias
            calibration = DinucleotideBias.load(cal_path)
        factory = None
        if args.model != "fixed_2bit_uniform":
            factory = ProbabilityModelFactory(args.model,
                                              lm_checkpoint=args.lm_checkpoint or exp_cfg.get("lm_checkpoint"),
                                              calibration=calibration, device=args.device)
        constraints = ConstraintConfig(**exp_cfg["codec"]["constraints"])
        positives, pos_groups = [], []
        for image_id in range(n_images):
            gray = load_image_gray("train", image_id)
            for variant in range(n_variants):
                positives.append(positive_dna(model_vq, gray, image_id, variant, args.model,
                                              factory, constraints, int(exp_cfg.get("ecc_parity", 0))))
                pos_groups.append(("img", image_id))
        target_len = int(np.median([len(s) for s in positives]))
        train_contigs = cfg["data"].get("train_contigs", ["chr1", "chr2", "chr3", "chr4"])
        reference_bases = int(cfg["data"].get("reference_bases", 200_000))
        ref_sequences = [stream_contig_sequence(data_cfg["fasta"], contig, max_bases=reference_bases)
                         for contig in train_contigs]
        ref_sequences = [s for s in ref_sequences if s]
        negative_pool = []
        rng = random.Random(seed)
        for contig_index, seq in enumerate(ref_sequences):
            for _ in range(n_variants * 6):
                if len(seq) <= target_len:
                    break
                start = rng.randrange(0, len(seq) - target_len + 1)
                window = seq[start:start + target_len]
                if "N" in window:
                    continue
                negative_pool.append((window, contig_index))
        used = set()
        negatives, neg_groups = [], []
        for target in [gc_content(s) for s in positives]:
            best, best_d, best_j, best_contig = None, 1e9, None, None
            for j, (window, contig_index) in enumerate(negative_pool):
                if j in used:
                    continue
                d = abs(gc_content(window) - target)
                if d < best_d:
                    best, best_d, best_j, best_contig = window, d, j, contig_index
            if best is None:
                break
            used.add(best_j)
            negatives.append(best)
            neg_groups.append(("neg", best_contig))
        sequences = positives + negatives
        labels = [1] * len(positives) + [0] * len(negatives)
        groups = pos_groups + neg_groups
        with dataset_path.open("w", encoding="utf-8") as fh:
            for seq, label, group in zip(sequences, labels, groups):
                fh.write(json.dumps({"seq": seq, "label": label, "group": list(group)}, sort_keys=True) + "\n")

    train_idx, val_idx, test_idx = grouped_split(groups, labels=labels, seed=seed,
                                                 test_fraction=det_cfg.test_fraction,
                                                 val_fraction=det_cfg.val_fraction)
    (out_dir / "splits.json").write_text(json.dumps({"train": train_idx, "val": val_idx, "test": test_idx}), encoding="utf-8")
    base = {"n_pos": len(positives), "n_neg": len(negatives), "target_length": target_len,
            "n_groups": len(set(groups)), "seed": seed, "model": args.model,
            "splits": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
            "class_balance": {"train": sum(labels[i] for i in train_idx),
                              "val": sum(labels[i] for i in val_idx),
                              "test": sum(labels[i] for i in test_idx)}}
    results = {}
    for kind, trainer, extra in (("kmer", train_kmer_detector, None), ("mlp", train_mlp_detector, None),
                                 ("cnn", train_cnn_detector, None)):
        if kind not in args.detectors:
            continue
        model, report = trainer(positives, negatives, groups=groups, config=det_cfg)
        if kind in ("kmer", "mlp"):
            import joblib
            joblib.dump(model, out_dir / ("%s_detector.joblib" % kind))
        else:
            torch.save({"state_dict": model.state_dict(), "config": {"cnn_length": det_cfg.cnn_length}},
                       out_dir / "cnn_detector.pt")
        report.update(base)
        (out_dir / ("%s_report.json" % kind)).write_text(json.dumps(report, indent=2), encoding="utf-8")
        results[kind] = report
    print(json.dumps({k: {"test": v.get("test"), "val": v.get("val"), "n_pos": v["n_pos"], "n_neg": v["n_neg"]}
                      for k, v in results.items()}, indent=2))
    print("wrote", out_dir)


if __name__ == "__main__":
    main()

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""在已保存的 group-disjoint test 划分上评估已保存的 detector。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from dna_mvp.detector import (CharCNN, bootstrap_auc_ci, classification_metrics,
                              feature_matrix, one_hot_encode)


def load_dataset(path):
    sequences, labels, groups = [], [], []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            sequences.append(row["seq"])
            labels.append(int(row["label"]))
            groups.append(tuple(row["group"]))
    return sequences, labels, groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detector-dir", default="artifacts/detectors/mvp_smoke")
    parser.add_argument("--kind", default="kmer", choices=["kmer", "mlp", "cnn"])
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn-length", type=int, default=768)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    root = Path(args.detector_dir)
    sequences, labels, groups = load_dataset(root / "dataset.jsonl")
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    idx = splits[args.split]
    y = [labels[i] for i in idx]
    if args.kind in ("kmer", "mlp"):
        import joblib
        model = joblib.load(root / ("%s_detector.joblib" % args.kind))
        X = feature_matrix([sequences[i] for i in idx])
        scores = model.predict_proba(X)[:, 1]
    else:
        blob = torch.load(root / "cnn_detector.pt", map_location="cpu", weights_only=False)
        model = CharCNN()
        model.load_state_dict(blob["state_dict"])
        model.eval()
        X = np.stack([one_hot_encode(sequences[i], blob["config"].get("cnn_length", args.cnn_length)) for i in idx])
        with torch.no_grad():
            scores = torch.sigmoid(model(torch.tensor(X))).numpy()
    metrics = classification_metrics(y, scores)
    lo, hi = bootstrap_auc_ci(y, scores, seed=args.seed)
    report = {"kind": args.kind, "split": args.split, "n": len(idx), "metrics": metrics, "auc_ci95": [lo, hi],
              "groups": sorted(set(str(groups[i]) for i in idx))}
    out = Path(args.output or (root / ("%s_%s_eval.json" % (args.kind, args.split))))
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""跨方法迁移：训练 P5G detector，再在 codebook DNA 上测试。

问题：只在本项目的 P5G 生成数据上训练的 detector，能否同样检测
更早的 fixed-2bit / random-codebook 序列？

数据集（全部由在 P5G train split 上一次性拟合的 detector 打分）：
  p5g_self               -- P5G held-out test split（in-distribution reference）
  p5g_fixed2bit_364      -- 相同 P5G frame 用 fixed 2-bit 重新编码（隔离 coder）
  legacy_fixed2bit_4184  -- artifacts/encoded/final500_20260830/test_*_fixed_2bit.fasta
  legacy_random_codebook -- .../test_*_random_codebook.fasta
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from dna_mvp.baselines import fixed_2bit_encode
from dna_mvp.detector import (DetectorConfig, bootstrap_auc_ci, feature_matrix,
                              one_hot_encode, train_cnn_detector, train_kmer_detector,
                              train_mlp_detector)
from dna_mvp.detector4 import load_rows, to_group_tuple
from dna_mvp.mvp5g_pipeline import gc_matched_negatives, load_reference_text

def read_fasta(path):
    return "".join(l.strip() for l in path.read_text().splitlines() if not l.startswith(">")).upper()

def sanitize(s):
    return "".join(ch for ch in s if ch in "ACGT")

def score_auc(model, pos_seqs, neg_seqs, kind, cfg, cnn_len=None):
    if kind in ("kmer", "mlp"):
        Xp = feature_matrix(pos_seqs, cfg.k_values)
        Xn = feature_matrix(neg_seqs, cfg.k_values)
        sp = model.predict_proba(Xp)[:, 1]; sn = model.predict_proba(Xn)[:, 1]
    else:
        L = int(cnn_len)
        Xp = np.stack([one_hot_encode(s, L) for s in pos_seqs])
        Xn = np.stack([one_hot_encode(s, L) for s in neg_seqs])
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(dev).eval()
        def sc(X):
            out = []
            with torch.no_grad():
                for i in range(0, len(X), 32):
                    xb = torch.tensor(X[i:i+32], dtype=torch.float32).to(dev)
                    out.extend(torch.sigmoid(model(xb)).cpu().tolist())
            return np.asarray(out)
        sp = sc(Xp); sn = sc(Xn)
    y = np.asarray([1]*len(pos_seqs) + [0]*len(neg_seqs))
    s = np.concatenate([sp, sn])
    auc = float(roc_auc_score(y, s))
    lo, hi = bootstrap_auc_ci(y, s, seed=42)
    return auc, [float(lo), float(hi)], float(np.mean(sp)), float(np.mean(sn))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p5g-dataset", default="artifacts/mvp5g_p/baseline/gen_marginal_b4/dataset.jsonl")
    ap.add_argument("--p5g-seqs", default="artifacts/mvp5g_p/baseline/gen_marginal_b4/sequences.jsonl")
    ap.add_argument("--legacy-dir", default="artifacts/encoded/final500_20260830")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cnn-epochs", type=int, default=12)
    ap.add_argument("--cnn-length", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default="artifacts/mvp5g_p/tables/transfer_codebook.json")
    args = ap.parse_args()
    cfg = DetectorConfig(seed=42, device=args.device, cnn_length=args.cnn_length,
                         cnn_epochs=args.cnn_epochs)
    rows = load_rows(args.p5g_dataset)
    pos = [r["seq"] for r in rows if r["label"] == 1]
    neg = [r["seq"] for r in rows if r["label"] == 0]
    groups = [to_group_tuple(r["group"]) for r in rows]
    print("P5G rows", len(rows), "pos_len", len(pos[0]), "neg_len", len(neg[0]), flush=True)
    print("fitting detectors on P5G train split ...", flush=True)
    km, rep_k = train_kmer_detector(pos, neg, groups=groups, config=cfg)
    ml, rep_m = train_mlp_detector(pos, neg, groups=groups, config=cfg)
    cn, rep_c = train_cnn_detector(pos, neg, groups=groups, config=cfg)
    in_dist = {"kmer": rep_k["test"]["auc"], "mlp": rep_m["test"]["auc"],
               "cnn": rep_c["test"]["auc"],
               "n_test": rep_k["n_test"]}
    print("in-distribution P5G test AUC:", json.dumps(in_dist), flush=True)
    ref = load_reference_text("chr22")
    # A. 相同 payload，fixed 2-bit coder
    frames = []
    with Path(args.p5g_seqs).open() as fh:
        for line in fh:
            if line.strip():
                frames.append(bytes.fromhex(json.loads(line)["frame_hex"]))
    cb_pos = [fixed_2bit_encode(f) for f in frames]
    L1 = len(cb_pos[0])
    gcs = [ (s.count("C")+s.count("G"))/len(s) for s in cb_pos ]
    cb_neg = [r["seq"] for r in gc_matched_negatives(ref, length=L1, gcs=gcs, n=len(cb_pos), tol=0.05, seed=1)]
    # B/C. legacy codebook 产物
    legacy = {}
    for tag, pat in (("legacy_fixed2bit", "*_fixed_2bit.fasta"),
                     ("legacy_random_codebook", "*_random_codebook.fasta")):
        files = sorted(Path(args.legacy_dir).glob(pat))[: args.limit]
        seqs = [sanitize(read_fasta(p)) for p in files]
        seqs = [s for s in seqs if s]
        if not seqs:
            continue
        L = int(np.median([len(s) for s in seqs]))
        g = [ (s.count("C")+s.count("G"))/max(1,len(s)) for s in seqs ]
        n = gc_matched_negatives(ref, length=L, gcs=g, n=len(seqs), tol=0.05, seed=2)
        legacy[tag] = (seqs, [r["seq"] for r in n])
    sets = {"p5g_fixed2bit_%d" % L1: (cb_pos, cb_neg)}
    sets.update(legacy)
    out = {"in_distribution_p5g_test": in_dist, "transfer": {}}
    print()
    print("%-32s %-18s %-18s %-18s" % ("transfer set", "kmer", "mlp", "cnn"))
    for name, (P, N) in sets.items():
        row = {}
        cells = []
        for kind, model in (("kmer", km), ("mlp", ml), ("cnn", cn)):
            try:
                auc, ci, mp, mn = score_auc(model, P, N, kind, cfg, cnn_len=args.cnn_length)
                row[kind] = {"auc": auc, "auc_ci95": ci, "pos_score_mean": mp, "neg_score_mean": mn}
                cells.append("%.4f %s" % (auc, str([round(x,3) for x in ci])))
            except Exception as exc:
                row[kind] = {"error": repr(exc)[:200]}
                cells.append("ERR")
        row["n_pos"] = len(P); row["n_neg"] = len(N)
        row["pos_len_median"] = int(np.median([len(s) for s in P]))
        out["transfer"][name] = row
        print("%-32s %-18s %-18s %-18s" % (name, *cells), flush=True)
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))
    print("wrote", p)

if __name__ == "__main__":
    raise SystemExit(main())

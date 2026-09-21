#!/usr/bin/env python
"""P5G detector suite 的 natural-vs-natural 对照。

问题：k-mer / MLP / CNN detector 在区分 P5G 生成 DNA 与真实 chr22 window 时
达到 AUC 0.89-0.998。这个分数是 "synthetic" 的证据，还是同一个 detector
同样也能区分两个自然序列类别？

Protocol
--------
1. 在 P5G train split 上一次性拟合三个 detector（与
   mvp5gp_transfer.py 相同）。
2. 对 detector 从未见过的 natural/natural 配对打分：
     natural chr22 halfA vs halfB      (within-contig null)
     natural chr21/1/19/X vs chr22      (cross-contig)
     dinucleotide-shuffled chr22 vs chr22
     mononucleotide-shuffled chr22 vs chr22
     uniform random vs chr22            (正对照 sanity check)
     P5G held-out test                  (in-distribution reference)
   raw window 和 GC-matched window 都报告。
3. 拟合全新的 natural-vs-natural detector（chr21 vs chr22、shuffle vs chr22），
   用相同特征衡量两个自然类别的可分性。

报告中所有 generated-vs-real AUC 都以 chr22 window 作为负样本。如果
detector 实际上只是在识别 "chr22"，那么 chr21 等会得正分，cross-contig
AUC 会接近 1。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from dna_mvp.detector import (DetectorConfig, bootstrap_auc_ci, feature_matrix,
                              one_hot_encode, train_cnn_detector, train_kmer_detector,
                              train_mlp_detector)
from dna_mvp.detector4 import load_rows, to_group_tuple
from dna_mvp.mvp5g_pipeline import load_contig_sequence

BASES = "ACGT"


def gc(seq):
    return (seq.count("C") + seq.count("G")) / max(1, len(seq))


def windows(seq, L, stride=None):
    stride = int(stride or L)
    return [seq[i:i + L] for i in range(0, len(seq) - L + 1, stride)]


def sample(seqs, n, seed):
    if len(seqs) <= n:
        return list(seqs)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(seqs), size=n, replace=False)
    return [seqs[int(i)] for i in idx]


def pair_by_gc(A, B, n, tol, seed):
    """返回 n 个 GC-matched 配对（a in A, b in B），满足 |gc(a)-gc(b)| <= tol。"""
    rng = np.random.default_rng(seed)
    ga = np.array([gc(s) for s in A]); gb = np.array([gc(s) for s in B])
    order = rng.permutation(len(A))
    used = np.zeros(len(B), dtype=bool)
    pa, pb = [], []
    for i in order:
        if len(pa) >= n:
            break
        d = np.abs(gb - ga[int(i)])
        d[used] = 9.0
        j = int(np.argmin(d))
        if d[j] > tol:
            continue
        used[j] = True
        pa.append(A[int(i)]); pb.append(B[j])
    return pa, pb


def doublet_shuffle(s, rng):
    """Altschul-Erikson：dinucleotide 计数相同的均匀随机序列。"""
    from collections import defaultdict
    edges = defaultdict(list)
    for i in range(len(s) - 1):
        edges[s[i]].append(s[i + 1])
    for k in edges:
        rng.shuffle(edges[k])
    stack = [s[0]]
    out = []
    while stack:
        v = stack[-1]
        if edges[v]:
            stack.append(edges[v].pop())
        else:
            out.append(stack.pop())
    out.reverse()
    return "".join(out)


def mono_shuffle(s, rng):
    a = list(s)
    rng.shuffle(a)
    return "".join(a)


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
                    xb = torch.tensor(X[i:i + 32], dtype=torch.float32).to(dev)
                    out.extend(torch.sigmoid(model(xb)).cpu().tolist())
            return np.asarray(out)
        sp = sc(Xp); sn = sc(Xn)
    y = np.asarray([1] * len(pos_seqs) + [0] * len(neg_seqs))
    s = np.concatenate([sp, sn])
    auc = float(roc_auc_score(y, s))
    lo, hi = bootstrap_auc_ci(y, s, seed=42)
    return auc, [float(lo), float(hi)], float(np.mean(sp)), float(np.mean(sn))


def full_suite(models, cfg, cnn_len, P, N, label):
    row = {}
    for kind, model in models.items():
        try:
            auc, ci, mp, mn = score_auc(model, P, N, kind, cfg, cnn_len=cnn_len)
            row[kind] = {"auc": auc, "auc_ci95": ci,
                         "pos_score_mean": mp, "neg_score_mean": mn}
        except Exception as exc:
            row[kind] = {"error": repr(exc)[:200]}
    row["n_pos"] = len(P); row["n_neg"] = len(N)
    row["pos_gc_mean"] = float(np.mean([gc(s) for s in P])) if P else None
    row["neg_gc_mean"] = float(np.mean([gc(s) for s in N])) if N else None
    return row


def fresh_detector(P, N, cfg, name, kind="kmer"):
    """在 natural-vs-natural 配对上拟合全新 detector；按 start 分组。"""
    groups = [("pos", i) for i in range(len(P))] + [("neg", i) for i in range(len(N))]
    if kind == "kmer":
        _m, rep = train_kmer_detector(P, N, groups=groups, config=cfg)
    else:
        _m, rep = train_mlp_detector(P, N, groups=groups, config=cfg)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p5g-dataset", default="artifacts/mvp5g_p/baseline/gen_marginal_b4/dataset.jsonl")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cnn-epochs", type=int, default=12)
    ap.add_argument("--cnn-length", type=int, default=1024)
    ap.add_argument("--length", type=int, default=2140)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--max-bases", type=int, default=8_000_000)
    ap.add_argument("--out", default="artifacts/mvp5g_p/tables/natural_control.json")
    args = ap.parse_args()
    cfg = DetectorConfig(seed=42, device=args.device, cnn_length=args.cnn_length,
                         cnn_epochs=args.cnn_epochs)
    L = int(args.length); N_NAT = int(args.n)
    rows = load_rows(args.p5g_dataset)
    pos = [r["seq"] for r in rows if r["label"] == 1]
    neg = [r["seq"] for r in rows if r["label"] == 0]
    groups = [to_group_tuple(r["group"]) for r in rows]
    print("P5G rows", len(rows), "L", len(pos[0]), flush=True)

    print("fitting P5G detectors (kmer/mlp/cnn) ...", flush=True)
    km, rep_k = train_kmer_detector(pos, neg, groups=groups, config=cfg)
    ml, rep_m = train_mlp_detector(pos, neg, groups=groups, config=cfg)
    cn, rep_c = train_cnn_detector(pos, neg, groups=groups, config=cfg)
    models = {"kmer": km, "mlp": ml, "cnn": cn}
    p5g_test_auc = {"kmer": rep_k["test"]["auc"], "mlp": rep_m["test"]["auc"],
                    "cnn": rep_c["test"]["auc"]}
    print("P5G in-distribution test AUC:", json.dumps(p5g_test_auc), flush=True)

    out = {"length": L, "n_per_class": N_NAT, "p5g_in_distribution_test": p5g_test_auc,
           "detector_fit_on": "P5G generated vs chr22 windows (600+600)",
           "sets": {}}

    # 同一协议下的 in-distribution reference
    out["sets"]["p5g_self_test_all"] = full_suite(
        models, cfg, args.cnn_length,
        sample(pos, N_NAT, 1), sample(neg, N_NAT, 2), "p5g_self")

    # ---- chr22 within-contig null：window 随机对半划分
    c22 = load_contig_sequence("chr22", max_bases=args.max_bases)
    w22 = windows(c22, L)
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(w22))
    half = len(perm) // 2
    nullA = [w22[int(i)] for i in perm[:half]]
    nullB = [w22[int(i)] for i in perm[half:]]
    out["sets"]["natural_chr22_null_halves"] = full_suite(
        models, cfg, args.cnn_length, sample(nullA, N_NAT, 3), sample(nullB, N_NAT, 4), "null")
    del w22, nullA, nullB

    # ---- cross-contig 自然配对 vs chr22
    cross = {}
    for contig in ("chr21", "chr1", "chr19", "chrX"):
        seq = load_contig_sequence(contig, max_bases=args.max_bases)
        w = windows(seq, L)
        rawP = sample(w, N_NAT, 11)
        rawN = sample(windows(c22, L), N_NAT, 12)
        key = "natural_%s_vs_chr22_raw" % contig
        out["sets"][key] = full_suite(models, cfg, args.cnn_length, rawP, rawN, "raw")
        gp, gn = pair_by_gc(w, windows(c22, L), N_NAT, 0.02, 13)
        key2 = "natural_%s_vs_chr22_gcmatched" % contig
        out["sets"][key2] = full_suite(models, cfg, args.cnn_length, gp, gn, "gcm")
        cross[contig] = {"raw": (rawP, rawN), "gcmatched": (gp, gn)}
        print("scored natural %s vs chr22 (raw %d / matched %d)" % (contig, len(rawP), len(gp)), flush=True)
        del seq, w, rawP, rawN

    # ---- chr22 的 composition-preserving shuffle
    rng = np.random.default_rng(21)
    base_w = sample(windows(c22, L), N_NAT, 31)
    dinuc = [doublet_shuffle(s, rng) for s in base_w]
    mono = [mono_shuffle(s, rng) for s in base_w]
    uni = ["".join(rng.choice(list(BASES), size=L)) for _ in range(N_NAT)]
    out["sets"]["shuffle_dinucleotide_vs_chr22"] = full_suite(
        models, cfg, args.cnn_length, dinuc, base_w, "dinuc")
    out["sets"]["shuffle_mononucleotide_vs_chr22"] = full_suite(
        models, cfg, args.cnn_length, mono, base_w, "mono")
    out["sets"]["uniform_random_vs_chr22"] = full_suite(
        models, cfg, args.cnn_length, uni, base_w, "uniform")

    # sanity：shuffle 的 GC 完全相同，因此此处 raw 与 GC-matched 一样
    gc_p, gc_n = pair_by_gc(dinuc, base_w, N_NAT, 0.02, 33)
    out["sets"]["shuffle_dinucleotide_vs_chr22_gcmatched"] = full_suite(
        models, cfg, args.cnn_length, gc_p, gc_n, "dinuc")

    # ---- fresh detector：两个 NATURAL 类别有多可分？
    fresh = {}
    cp, cng = cross["chr21"]["gcmatched"]
    fresh["chr21_vs_chr22_gcmatched"] = {
        "kmer": fresh_detector(cp, cng, cfg, "chr21v22", "kmer"),
        "mlp": fresh_detector(cp, cng, cfg, "chr21v22", "mlp")}
    fresh["dinuc_shuffle_vs_chr22"] = {
        "kmer": fresh_detector(gc_p, gc_n, cfg, "dinuc", "kmer"),
        "mlp": fresh_detector(gc_p, gc_n, cfg, "dinuc", "mlp")}
    cc = sample(cross["chr1"]["gcmatched"][0], N_NAT, 41)
    cc2 = sample(cross["chr1"]["gcmatched"][1], N_NAT, 42)
    fresh["chr1_vs_chr22_gcmatched"] = {
        "kmer": fresh_detector(cc, cc2, cfg, "chr1v22", "kmer"),
        "mlp": fresh_detector(cc, cc2, cfg, "chr1v22", "mlp")}
    out["fresh_natural_detectors"] = fresh

    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))

    print()
    print("%-44s %-22s %-22s %-22s" % ("set", "kmer", "mlp", "cnn"))
    for name, row in out["sets"].items():
        cells = []
        for kind in ("kmer", "mlp", "cnn"):
            c = row.get(kind, {})
            cells.append("%.4f %s" % (c["auc"], str([round(x, 3) for x in c["auc_ci95"]]))
                         if "auc" in c else "ERR")
        print("%-44s %-22s %-22s %-22s" % (name, *cells), flush=True)
    print()
    for name, row in fresh.items():
        for kind in ("kmer", "mlp"):
            rep = row[kind]
            print("fresh %-30s %-5s test AUC %.4f  train %.4f" % (
                name, kind, rep["test"]["auc"], rep["train"]["auc"]), flush=True)
    print("wrote", p)


if __name__ == "__main__":
    raise SystemExit(main())

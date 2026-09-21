#!/usr/bin/env python
"""完全微调的 HyenaDNA detector（DNA2 SFT）能否检测 P5G？

被测 detector
-------------------
    DNA2: DNAImageClassifier = HyenaDNA-medium-160k backbone，完全微调
    + mean-pool MLP(256->128->1) sequence head -> P(is_modified)。
    在 T2T hs1 chr1-18 的 40kb 片段上训练，随机 4096 bp window 被
    2-bit CIFAR-10 grayscale image 替换（在其自身测试集上 AUC 1.0）。
    checkpoint: DNA2/outputs/checkpoints/best_full_train.pt

Protocol（与 DNA2/src + scripts/sft_hyenadna_scale.py 一致）
----------------------------------------------------------
    host   = 来自 DNA2 val 的自然 40kb 片段（chr19/20，P5G 从未使用）
    sample = 将某个 window 替换为被测序列后的 host
    natural = 纯 host（负类）

Groups
------
    natural_40k            纯自然 host（负样本）
    natural_replace_2140   host window 被替换为另一个自然 window
                           （插入操作的负对照）
    p5g_marginal           P5G baseline marginal molecule（2140 nt）
    p5g_uncal              P5G baseline uncalibrated molecule（1920 nt）
    p5g_trimmed            P5G marginal，去除 decoder 不可见的 filler
    codec_fixed_2bit       legacy 参考（4184 nt，预期 AUC ~1.0）
    codec_random_codebook  legacy 参考（8368 nt，预期 AUC ~0.84）
    codec_lm_greedy        legacy 参考（8368 nt，预期 AUC ~0.5）
"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DNA2 = Path("/work/home/lifex/qinxiao/project/DNA/DNA2")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DNA2 / "src"))
sys.path.insert(0, str(DNA2))
import numpy as np


def read_fasta(path: Path) -> str:
    return "".join(l.strip() for l in path.read_text().splitlines()
                   if l and not l.startswith(">"))


def trim_cycle_pad(block: str) -> str:
    L = len(block)
    for m in range(1, L):
        if block[m:] == block[:L - m]:
            return block[:m]
    return block


def p5g_trimmed(dna: str, block_total: int = 428, data_len: int = 364) -> str:
    out = []
    for i in range(len(dna) // block_total):
        out.append(trim_cycle_pad(dna[i * block_total:i * block_total + data_len]))
        out.append(dna[i * block_total + data_len:i * block_total + block_total])
    return "".join(out)


def load_p5g(gen_dir: Path, limit: int):
    rows = [json.loads(l) for l in (gen_dir / "sequences.jsonl").read_text().splitlines() if l.strip()]
    return [r["dna"] for r in rows[:limit]]


def auroc(nat, syn):
    pos = 0.0
    for s in syn:
        for n in nat:
            pos += 1.0 if s > n else 0.5 if s == n else 0.0
    return pos / (len(nat) * len(syn))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(DNA2 / "outputs/checkpoints/best_full_train.pt"))
    ap.add_argument("--segments", default=str(DNA2 / "data/segments/val_40000bp.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-natural", type=int, default=100)
    ap.add_argument("--n-per-method", type=int, default=60)
    ap.add_argument("--out", default="artifacts/mvp5g_p/tables/sft_hyenadna_p5g.json")
    args = ap.parse_args()

    from stc_detect_test import load_detection_model, run_detection
    print("loading SFT detector ...", flush=True)
    t0 = time.time()
    model = load_detection_model(args.checkpoint, args.device)
    print("  loaded in %.1fs" % (time.time() - t0), flush=True)

    segs = json.loads(Path(args.segments).read_text())
    rng = random.Random(20260920)
    idx = rng.sample(range(len(segs)), min(len(segs), 4000))
    hosts = [segs[i]["sequence"] for i in idx]
    n_per = int(args.n_per_method)
    h = 0

    def take_host():
        nonlocal h
        s = hosts[h % len(hosts)]; h += 1
        return s

    def insert(host: str, dna: str, rng2):
        start = rng2.randint(0, len(host) - len(dna))
        return host[:start] + dna + host[start + len(dna):]

    samples = []  # (group, name, seq)
    nat_segs = hosts[: args.n_natural]
    h = args.n_natural
    for i, s in enumerate(nat_segs):
        samples.append(("natural_40k", "natural_%d" % i, s))

    # 负对照：将一个 2140 window 替换为另一个自然 window
    r2 = random.Random(7)
    for i in range(40):
        host = take_host()
        win = nat_segs[i % len(nat_segs)]
        samples.append(("natural_replace_2140", "natrep_%d" % i, insert(host, win, r2)))

    # P5G
    for tag, gdir in (("p5g_marginal", "artifacts/mvp5g_p/baseline/gen_marginal_b4"),
                      ("p5g_uncal", "artifacts/mvp5g_p/baseline/gen_uncal_b4")):
        dnas = load_p5g(ROOT / gdir, n_per)
        for i, dna in enumerate(dnas):
            samples.append((tag, "%s_%d" % (tag, i), insert(take_host(), dna, r2)))
    dnas = load_p5g(ROOT / "artifacts/mvp5g_p/baseline/gen_marginal_b4", n_per)
    for i, dna in enumerate(dnas):
        samples.append(("p5g_trimmed", "p5gtrim_%d" % i, insert(take_host(), p5g_trimmed(dna), r2)))

    # legacy 参考序列
    enc = ROOT / "artifacts/encoded/final500_20260830"
    for gname, pat in (("codec_fixed_2bit", "test_{}_fixed_2bit"),
                       ("codec_random_codebook", "test_{}_random_codebook"),
                       ("codec_lm_greedy", "test_{}_lm_greedy_bs1")):
        for i in range(n_per):
            fp = enc / (pat.format(i) + ".fasta")
            if not fp.is_file():
                continue
            samples.append((gname, "%s_%d" % (gname, i), insert(take_host(), read_fasta(fp), r2)))

    seqs = [s[2] for s in samples]
    print("scoring %d sequences of %d bp ..." % (len(seqs), len(seqs[0])), flush=True)
    t1 = time.time()
    scores = run_detection(model, seqs, args.device, batch_size=args.batch_size)
    print("  scored in %.1fs" % (time.time() - t1), flush=True)

    rows = [{"group": g, "name": n, "p_modified": round(float(s), 6), "length": len(q)}
            for (g, n, q), s in zip(samples, scores)]
    nat = [r["p_modified"] for r in rows if r["group"] == "natural_40k"]
    report = {"checkpoint": args.checkpoint, "n_natural": len(nat),
              "natural_p_mean": round(float(np.mean(nat)), 6),
              "natural_p_max": round(float(np.max(nat)), 6), "groups": {}}
    print()
    print("%-24s %4s %10s %10s %10s %8s %8s" % (
        "group", "n", "meanP", "medianP", "maxP", "det@0.5", "AUROC"))
    for g in sorted(set(r["group"] for r in rows)):
        v = [r["p_modified"] for r in rows if r["group"] == g]
        det = sum(1 for x in v if x > 0.5)
        a = 0.5 if g == "natural_40k" else auroc(nat, v)
        report["groups"][g] = {"n": len(v), "mean_p": round(float(np.mean(v)), 6),
                               "median_p": round(float(np.median(v)), 6),
                               "max_p": round(float(np.max(v)), 6),
                               "min_p": round(float(np.min(v)), 6),
                               "detected_frac": round(det / len(v), 4),
                               "auroc_vs_natural": round(a, 4)}
        print("%-24s %4d %10.4f %10.4f %10.4f %8.2f %8.4f" % (
            g, len(v), np.mean(v), np.median(v), np.max(v), det / len(v), a), flush=True)
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"summary": report, "rows": rows}, indent=2))
    print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

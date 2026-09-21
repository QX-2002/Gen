#!/usr/bin/env python
"""在 DNA2 SFT hyenaDNA 检测器上大规模检测本项目 codebook 生成的 DNA：
按方法报告检出数 / 比例（P>0.5）以及与天然 40 kb 片段的 AUROC。

协议复现检测器的训练分布（天然 40 kb 片段中用生成 DNA 替换一个窗口 =
正样本；纯天然 = 负样本），每个 codec 方法使用 50 张图像。复用 DNA2
的 loader/scorer。

用法:
    conda run -n Genesis2.5.1 python scripts/sft_hyenadna_scale.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DNA2 = Path("/work/home/lifex/qinxiao/project/DNA/DNA2")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DNA2 / "src"))
sys.path.insert(0, str(DNA2))

import numpy as np  # noqa: E402

OUT = ROOT / "artifacts" / "hyenadna_sft_scale"


def read_fasta(path: Path) -> str:
    return "".join(l.strip() for l in path.read_text().splitlines()
                   if l and not l.startswith(">"))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(DNA2 / "outputs/checkpoints/best_full_train.pt"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--n-natural", type=int, default=100)
    p.add_argument("--n-per-method", type=int, default=50)
    p.add_argument("--images", default=None, help="comma list, else 0..n-1")
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    from stc_detect_test import load_detection_model, run_detection

    print("加载 SFT 检测模型 ...", flush=True)
    t0 = time.time()
    model = load_detection_model(args.checkpoint, args.device)
    print(f"  加载耗时 {time.time() - t0:.1f}s", flush=True)

    with open(DNA2 / "data/segments/val_40000bp.json") as f:
        segs = json.load(f)
    n_need = args.n_natural + 4 * args.n_per_method + args.n_per_method + 40
    rng = random.Random(20260903)
    indices = rng.sample(range(len(segs)), min(n_need, len(segs)))
    natural_segs = [segs[i]["sequence"] for i in indices[: args.n_natural]]
    hosts = [segs[i]["sequence"] for i in indices[args.n_natural :]]

    imgs = [int(x) for x in args.images.split(",")] if args.images else list(range(args.n_per_method))
    samples = []  # (group, name, seq)
    for i, s in enumerate(natural_segs):
        samples.append(("natural_40k", f"natural_{i}", s))

    enc = ROOT / "artifacts/encoded/final500_20260830"
    groups = [("fixed_2bit", "test_{}_fixed_2bit"),
              ("random_codebook", "test_{}_random_codebook"),
              ("rule_greedy", "test_{}_rule_greedy_bs1"),
              ("lm_greedy", "test_{}_lm_greedy_bs1"),
              ("lm_beam8", "test_{}_lm_beam_bs8")]
    hi = 0
    for gname, pat in groups:
        for img in imgs:
            fp = enc / (pat.format(img) + ".fasta")
            if not fp.is_file():
                continue
            dna = read_fasta(fp)
            host = hosts[hi]; hi += 1
            start = rng.randint(0, len(host) - len(dna))
            mod = host[:start] + dna + host[start + len(dna):]
            assert len(mod) == 40000, (len(mod), len(dna))
            samples.append((f"codec_{gname}", f"img{img}", mod))

    # markov_beam（markov30 run）
    mk_dir = ROOT / "artifacts/encoded/markov30"
    mk_files = sorted(mk_dir.glob("*.fasta"))[: args.n_per_method]
    for fp in mk_files:
        dna = read_fasta(fp)
        host = hosts[hi]; hi += 1
        start = rng.randint(0, len(host) - len(dna))
        mod = host[:start] + dna + host[start + len(dna):]
        samples.append(("codec_markov_beam", fp.stem, mod))

    seqs = [s[2] for s in samples]
    names = [(s[0], s[1]) for s in samples]
    print(f"评分 {len(seqs)} 条 ...", flush=True)
    t1 = time.time()
    scores = run_detection(model, seqs, args.device, batch_size=args.batch_size)
    print(f"  评分耗时 {time.time() - t1:.1f}s", flush=True)

    rows = [{"group": g, "name": n, "length": len(s), "p_modified": round(float(sc), 6)}
            for (g, n), s, sc in zip(names, seqs, scores)]
    (OUT / "results.json").write_text(json.dumps(rows, indent=1) + "\n")

    nat = [r["p_modified"] for r in rows if r["group"] == "natural_40k"]
    th = args.threshold
    report = {"threshold": th, "n_natural": len(nat),
              "natural_p_mean": round(float(np.mean(nat)), 5),
              "natural_p_max": round(float(np.max(nat)), 5), "methods": {}}
    print(f"\n阈值 P> {th} 记为检出；natural n={len(nat)} (P 均值 {np.mean(nat):.4f}, 最大 {max(nat):.4f})")
    print(f"{'方法':<24} {'n':>3} {'检出':>4} {'占比':>7} {'AUROC':>7} {'P均值':>8} {'P中位':>8} {'P最大':>7}")
    for g in sorted(set(r["group"] for r in rows)):
        if g == "natural_40k":
            continue
        v = [r["p_modified"] for r in rows if r["group"] == g]
        det = sum(1 for x in v if x > th)
        frac = det / len(v)
        auroc = _auroc(nat, v)
        report["methods"][g] = {
            "n": len(v), "detected": det, "detected_fraction": round(frac, 4),
            "auroc_vs_natural": round(auroc, 4),
            "p_mean": round(float(np.mean(v)), 5),
            "p_median": round(float(np.median(v)), 5),
            "p_max": round(float(np.max(v)), 5),
            "p_min": round(float(np.min(v)), 5),
        }
        print(f"{g:<24} {len(v):>3} {det:>4} {frac:>7.1%} {auroc:>7.3f} "
              f"{np.mean(v):>8.4f} {np.median(v):>8.4f} {np.max(v):>7.4f}")
    (OUT / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n结果: {OUT}")
    return 0


def _auroc(nat, syn):
    pos = 0.0
    for s in syn:
        for n in nat:
            pos += 1.0 if s > n else 0.5 if s == n else 0.0
    return pos / (len(nat) * len(syn))


if __name__ == "__main__":
    raise SystemExit(main())

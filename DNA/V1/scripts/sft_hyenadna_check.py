#!/usr/bin/env python
"""使用 DNA2 **SFT** HyenaDNA 检测器（在 best_full_train.pt 上微调的
DNAImageClassifier）检测本项目生成的 DNA。

复现检测器的训练分布：正样本为用生成 DNA 替换一个窗口的天然 40 kb
片段；负样本为纯天然 40 kb 片段。另外单独对 camouflage 输出（40 kb）
评分。

分组：
* natural_40k          -- 40 个天然 40 kb 片段（负样本）
* codec_inctx_<method> -- 天然 40 kb + 替换一个窗口的 8,368-nt codec DNA
                          （正样本），对应 random/rule/lm_greedy/lm_beam8
* fixed2bit_inctx      -- 4,184-nt fixed_2bit 替换
* camouflage_40k       -- camouflage 输出裁剪到 40 kb（单独评估）

用法:
    conda run -n Genesis2.5.1 python scripts/sft_hyenadna_check.py \
        [--checkpoint /work/home/lifex/qinxiao/project/DNA/DNA2/outputs/checkpoints/best_full_train.pt]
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
import torch  # noqa: E402

OUT = ROOT / "artifacts" / "hyenadna_sft_check"


def read_fasta(path: Path) -> str:
    return "".join(l.strip() for l in path.read_text().splitlines()
                   if l and not l.startswith(">"))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(DNA2 / "outputs/checkpoints/best_full_train.pt"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--n-natural", type=int, default=40)
    p.add_argument("--n-images", type=int, default=5, help="images per codec method")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- 加载 SFT detector ----
    from stc_detect_test import load_detection_model, run_detection

    print("加载 SFT 检测模型 ...", flush=True)
    t0 = time.time()
    model = load_detection_model(args.checkpoint, args.device)
    print(f"  加载耗时 {time.time() - t0:.1f}s", flush=True)

    # ---- 天然片段（负样本 + host）----
    with open(DNA2 / "data/segments/val_40000bp.json") as f:
        segs = json.load(f)
    rng = random.Random(20260902)
    indices = rng.sample(range(len(segs)), args.n_natural + 40)  # 额外的 host
    natural_segs = [segs[i]["sequence"] for i in indices[: args.n_natural]]
    host_segs = [segs[i]["sequence"] for i in indices[args.n_natural :]]

    samples = []  # (group, name, seq)

    for i, s in enumerate(natural_segs):
        samples.append(("natural_40k", f"natural_{i}", s))

    # ---- 来自 final500 的 in-context 正样本（8368 nt codec）----
    enc = ROOT / "artifacts/encoded/final500_20260830"
    methods = [("random_codebook", "test_{}_random_codebook"),
               ("rule_greedy", "test_{}_rule_greedy_bs1"),
               ("lm_greedy", "test_{}_lm_greedy_bs1"),
               ("lm_beam8", "test_{}_lm_beam_bs8")]
    host_i = 0
    for method, pat in methods:
        for img in range(args.n_images):
            fp = enc / (pat.format(img) + ".fasta")
            if not fp.is_file():
                continue
            dna = read_fasta(fp)
            host = host_segs[host_i]
            host_i += 1
            start = rng.randint(0, len(host) - len(dna))
            mod = host[:start] + dna + host[start + len(dna):]
            assert len(mod) == 40000
            samples.append((f"codec_inctx_{method}", f"img{img}", mod))

    # fixed_2bit（4184 nt）
    for img in range(4):
        fp = enc / f"test_{img}_fixed_2bit.fasta"
        if not fp.is_file():
            continue
        dna = read_fasta(fp)
        host = host_segs[host_i]
        host_i += 1
        start = rng.randint(0, len(host) - len(dna))
        samples.append(("fixed2bit_inctx", f"img{img}",
                        host[:start] + dna + host[start + len(dna):]))

    # markov_beam（image 0）
    mk = list((ROOT / "artifacts/encoded/smoke_markov").glob("*.fasta"))
    if mk:
        dna = read_fasta(mk[0])
        host = host_segs[host_i]
        host_i += 1
        start = rng.randint(0, len(host) - len(dna))
        samples.append(("codec_inctx_markov_beam", "img0",
                        host[:start] + dna + host[start + len(dna):]))

    # camouflage（裁剪到 40000）
    for fp in sorted((ROOT / "artifacts/camouflage").glob("camouflage_test_*.fasta")):
        dna = read_fasta(fp)
        samples.append(("camouflage_40k", fp.stem, dna[:40000]))

    # ---- 评分 ----
    seqs = [s[2] for s in samples]
    names = [(s[0], s[1]) for s in samples]
    print(f"评分 {len(seqs)} 条（batch {args.batch_size}）...", flush=True)
    t1 = time.time()
    scores = run_detection(model, seqs, args.device, batch_size=args.batch_size)
    print(f"  评分耗时 {time.time() - t1:.1f}s", flush=True)

    rows = [{"group": g, "name": n, "length": len(s),
             "p_modified": round(float(sc), 5)} for (g, n), s, sc in zip(names, seqs, scores)]
    (OUT / "results.json").write_text(json.dumps(rows, indent=1) + "\n")

    # ---- 汇总 ----
    nat = [r["p_modified"] for r in rows if r["group"] == "natural_40k"]
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r["p_modified"])
    print(f"\n{'组':<26} {'n':>3} {'P(modified) 均值':>16} {'范围':>22} {'AUROC vs 天然':>14} {'检出':>4}")
    print(f"{'natural_40k':<26} {len(nat):>3} {np.mean(nat):>16.4f} "
          f"[{min(nat):.3f},{max(nat):.3f}]".replace("[", "[").replace("]", "]"))
    for g in sorted(groups):
        if g == "natural_40k":
            continue
        v = groups[g]
        a = _auroc(nat, v)
        det = a > 0.9
        print(f"{g:<26} {len(v):>3} {np.mean(v):>16.4f} [{min(v):.3f},{max(v):.3f}] "
              f"{a:>14.3f} {'是' if det else '否'}")
    summary = {"n_natural": len(nat), "rows_summary": {
        g: {"n": len(v), "mean_p": float(np.mean(v)), "min_p": float(min(v)),
            "max_p": float(max(v)), "auroc_vs_natural": float(_auroc(nat, v))}
        for g, v in groups.items()}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return 0


def _auroc(nat, syn):
    pos = 0.0
    for s in syn:
        for n in nat:
            pos += 1.0 if s > n else 0.5 if s == n else 0.0
    return pos / (len(nat) * len(syn))


if __name__ == "__main__":
    raise SystemExit(main())

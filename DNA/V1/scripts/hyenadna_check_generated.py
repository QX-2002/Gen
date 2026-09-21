#!/usr/bin/env python
"""使用 DNA2 HyenaDNA zero-shot surprisal 检测器，检查本项目生成的
DNA 序列能否与天然 DNA 区分开。

复用 ``DNA2/src/hyenadna_zeroshot_detect.py`` 中完全相同的评分函数
（load_hyenadna_model、compute_per_token_surprisal、detect_sample）：
逐碱基 next-token surprisal，再用 4096-bp 窗口的 max-mean 作为
序列级得分。

评分的分组（比较时长度相同）：
* natural_41k  -- 真实无 N 窗口（含 camouflage 模板 locus）
* camouflage_41k -- 参考模板输出（41,840 nt）
* natural_8k / plain_codec_8k -- 天然窗口 vs final500 codec 输出
* natural_4k / fixed_2bit_4k -- 2-bit baseline 的同类对比

用法:
    conda run -n Genesis2.5.1 python scripts/hyenadna_check_generated.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/work/home/lifex/qinxiao/project/DNA/DNA2/src")

import numpy as np  # noqa: E402

from hyenadna_zeroshot_detect import (  # noqa: E402
    compute_per_token_surprisal,
    detect_sample,
    load_hyenadna_model,
)

OUT_DIR = ROOT / "artifacts" / "hyenadna_check"


def read_fasta(path: Path) -> str:
    return "".join(
        l.strip()
        for l in path.read_text().splitlines()
        if l and not l.startswith(">")
    )


def clean_window(fasta, idx, contig, start, length) -> str:
    from dna_lm.fasta import read_region

    r = read_region(fasta, contig, start, start + length, index=idx)
    assert all(c in "ACGT" for c in r), f"{contig}:{start} 含 N"
    return r


def collect_natural(fasta, idx, length, n):
    """跨染色体的确定性无 N 窗口（先到先得，取首个可用窗口）。"""
    contigs = ["chr1", "chr2", "chr3", "chr4", "chr5", "chr7", "chr8", "chr9",
               "chr10", "chr11", "chr12", "chr14", "chr15", "chr16", "chr17",
               "chr18", "chr19", "chr20", "chr21", "chr22", "chrX", "chrY"]
    out = []
    for contig in contigs:
        if len(out) >= n:
            break
        rec = idx[contig]
        L = rec.seq_length
        got = False
        for wstart in range(0, max(0, L - length), max(length, 100_000)):
            try:
                win = clean_window(fasta, idx, contig, wstart, length)
            except AssertionError:
                continue
            out.append((contig, wstart))
            got = True
            break
        if not got:
            # 回退：在该 contig 内扫描第一段干净连续区
            from dna_lm.fasta import read_region

            for wstart in range(0, L, 5_000_000):
                r = read_region(fasta, contig, wstart, min(wstart + 5_000_000, L), index=idx)
                run = 0
                pos = -1
                for i, c in enumerate(r):
                    if c in "ACGT":
                        if run == 0:
                            pos = i
                        run += 1
                        if run >= length:
                            out.append((contig, wstart + pos))
                            got = True
                            break
                    else:
                        run = 0
                if got:
                    break
        if got and len(out) >= n:
            break
    return out


def main() -> int:
    device = "cuda"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fasta = "dataset/T2Ths1/hs1.fa"
    from dna_lm.fasta import load_fasta_index

    idx = load_fasta_index(fasta)

    print("加载 HyenaDNA medium ...", flush=True)
    t0 = time.time()
    model = load_hyenadna_model(device)
    print(f"  加载耗时 {time.time() - t0:.1f}s", flush=True)

    samples = []  # (group, name, seq)

    # --- natural 41.8 kb 对照（全基因组范围内找到的长干净连续区）---
    long_runs = [("chr14", 260775), ("chr1", 2174951), ("chr7", 56524205),
                 ("chr1", 2091055), ("chr22", 277837), ("chrY", 21367),
                 ("chrX", 18033), ("chr6", 158515459)]
    for ci, (contig, start) in enumerate(long_runs):
        samples.append((f"natural_41k", f"{contig}:{start}", clean_window(fasta, idx, contig, start, 41840)))

    # --- camouflage 输出（41,840 nt）---
    for fp in sorted((ROOT / "artifacts/camouflage").glob("camouflage_test_*.fasta")):
        samples.append(("camouflage_41k", fp.stem, read_fasta(fp)))

    # --- natural 8,368-nt 窗口 ---
    for ci, (contig, start) in enumerate(collect_natural(fasta, idx, 8368, 10)):
        samples.append((f"natural_8k", f"{contig}:{start}", clean_window(fasta, idx, contig, start, 8368)))

    # --- plain codec 输出（8,368 nt）---
    enc = ROOT / "artifacts/encoded/final500_20260830"
    for img in (0, 7, 100):
        for method in ("random_codebook", "rule_greedy", "lm_greedy", "lm_beam_bs8"):
            fp = enc / f"test_{img}_{method}.fasta"
            if fp.is_file():
                samples.append(("codec_8k", f"test_{img}_{method}", read_fasta(fp)))
    for fp in sorted((ROOT / "artifacts/encoded/smoke_markov").glob("*.fasta")):
        samples.append(("codec_8k", "markov_beam_test0", read_fasta(fp)))

    # --- fixed_2bit（4,184 nt）+ natural 4,184 ---
    for ci, (contig, start) in enumerate(collect_natural(fasta, idx, 4184, 4)):
        samples.append(("natural_4k", f"{contig}:{start}", clean_window(fasta, idx, contig, start, 4184)))
    for img in (0, 7):
        fp = enc / f"test_{img}_fixed_2bit.fasta"
        if fp.is_file():
            samples.append(("fixed2bit_4k", f"test_{img}", read_fasta(fp)))

    # --- 评分 ---
    rows = []
    for gi, (group, name, seq) in enumerate(samples):
        t1 = time.time()
        surp = compute_per_token_surprisal(model, seq, device)
        seq_score, _ = detect_sample(surp)
        mean_s = float(surp[1:].mean()) if len(surp) > 1 else 0.0
        rows.append({"group": group, "name": name, "length": len(seq),
                     "mean_surprisal": round(mean_s, 4),
                     "seq_score": round(seq_score, 4),
                     "elapsed_s": round(time.time() - t1, 1)})
        print(f"[{gi + 1}/{len(samples)}] {group:14s} {name:28s} len={len(seq):6d} "
              f"mean_s={mean_s:.4f} seq_score={seq_score:.4f}", flush=True)

    (OUT_DIR / "results.json").write_text(json.dumps(rows, indent=1) + "\n")

    # --- 汇总：按相同长度分组 ---
    print("\n== 摘要（按长度分组）==")
    summary = summarize(rows)
    print(json.dumps(summary, indent=1))
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return 0


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["length"], {}).setdefault(r["group"], []).append(r)
    out = {}
    for length in sorted(groups):
        gs = groups[length]
        for g, rs in gs.items():
            means = [r["mean_surprisal"] for r in rs]
            scores = [r["seq_score"] for r in rs]
            out.setdefault(str(length), {})[g] = {
                "n": len(rs),
                "mean_surprisal_mean": round(float(np.mean(means)), 4),
                "mean_surprisal_std": round(float(np.std(means)), 4),
                "seq_score_mean": round(float(np.mean(scores)), 4),
                "seq_score_std": round(float(np.std(scores)), 4),
            }
        # 该长度下的跨组区分度
        lg = list(gs.keys())
        for i, g1 in enumerate(lg):
            for g2 in lg[i + 1:]:
                a = [r["mean_surprisal"] for r in gs[g1]]
                b = [r["mean_surprisal"] for r in gs[g2]]
                # g2 高于 max(g1) 的比例以及 AUROC(g1 natural, g2 synthetic)
                if g1.startswith("natural"):
                    nat, syn = a, b
                elif g2.startswith("natural"):
                    nat, syn = b, a
                else:
                    continue
                above = sum(1 for s in syn if s > max(nat)) / len(syn)
                auroc = _auroc(nat, syn)
                key = f"{length}|{g1}_vs_{g2}"
                out.setdefault(str(length), {})[key] = {
                    "frac_syn_above_nat_max": round(above, 3),
                    "auroc_nat_vs_syn": round(auroc, 4),
                }
    return out


def _auroc(nat, syn):
    """P(score(syn) > score(nat))，并列按 0.5 计。"""
    pos = 0.0
    for s in syn:
        for n in nat:
            pos += 1.0 if s > n else 0.5 if s == n else 0.0
    return pos / (len(nat) * len(syn))


if __name__ == "__main__":
    raise SystemExit(main())

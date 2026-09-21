#!/usr/bin/env python
"""编码效率对比：legacy codebook pipeline vs P5G。

两侧使用相同指标（项目约定，MVP.md）：
    bits_per_nt = frame information bits / DNA length

来源
-------
legacy: artifacts/encoded/final500_20260830/test_*_<method>.json
        frame = 1046 B = header(18) + payload(1024 raw 32x32 grayscale) + crc(4)
        method fixed_2bit   -> 4184 nt (4 nt/byte)
        method random_codebook / lm_* / rule_greedy -> 8368 nt (8 nt/byte)
P5G:    artifacts/mvp5g_p/**/summary.json
        frame = 91 B (P5G header 27 B + 64 B VQ-VAE latent, 8x8 codes)

报告两种口径，因为两条 pipeline 承载的 source 并不相同：
legacy payload 是无损 1024-B grayscale image，P5G payload 是
64-B 有损 VQ-VAE latent。"bits/nt" 是 channel-density 指标；
"nt per image" 是任务指标。二者指向相反方向。
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def trim_cycle_pad(block: str) -> str:
    L = len(block)
    for m in range(1, L):
        if block[m:] == block[:L - m]:
            return block[:m]
    return block


def legacy_table(root: Path):
    by = {}
    for f in sorted(root.glob("test_*.json")):
        d = json.loads(f.read_text())
        by.setdefault(d["method"], []).append(d)
    out = {}
    for m, rows in sorted(by.items()):
        lens = np.array([r["dna_length"] for r in rows], float)
        fb = np.array([r["frame_bytes"] for r in rows], float)
        pb = np.array([r["payload_bytes"] for r in rows], float)
        out[m] = {
            "n": len(rows), "dna_len_mean": float(lens.mean()),
            "frame_bytes": float(fb.mean()), "payload_bytes": float(pb.mean()),
            "bits_per_nt_frame": float((fb * 8 / lens).mean()),
            "bits_per_nt_payload": float((pb * 8 / lens).mean()),
            "ecc": "none (crc32 only)",
            "source": "raw 32x32 grayscale (lossless)",
        }
    return out


def p5g_table(root: Path):
    out = {}
    for f in sorted(root.rglob("summary.json")):
        try:
            s = json.loads(f.read_text())
        except Exception:
            continue
        if "dna_length_mean" not in s or "bits_per_nt_mean" not in s:
            continue
        name = str(f.parent.relative_to(root))
        out[name] = {
            "tag": s.get("tag"), "payloads": s.get("payloads"),
            "dna_len_mean": s.get("dna_length_mean"),
            "bits_per_nt_mean": s.get("bits_per_nt_mean"),
            "frame_bytes": s.get("bits_per_nt_mean", 0) * s.get("dna_length_mean", 0) / 8,
            "latent_bits": s.get("latent_nominal_bits"),
            "params": s.get("params"),
        }
    return out


def filler_decomposition(gen_dir: Path, limit: int = 120):
    seq = gen_dir / "sequences.jsonl"
    if not seq.is_file():
        return {}
    rows = [json.loads(l) for l in seq.read_text().splitlines() if l.strip()][:limit]
    B = 428; L = 364; PAR = 64
    emit, par, phys, fbits = [], [], [], []
    for r in rows:
        e = 0
        for i in range(len(r["dna"]) // B):
            e += len(trim_cycle_pad(r["dna"][i * B:i * B + L]))
        emit.append(e); par.append((len(r["dna"]) // B) * PAR)
        phys.append(len(r["dna"])); fbits.append(r["frame_bytes"] * 8)
    emit = float(np.mean(emit)); par = float(np.mean(par));
    phys = float(np.mean(phys)); fbits = float(np.mean(fbits))
    return {"n_sampled": len(rows), "emitted_data_bases": emit,
            "rs_parity_bases": par, "filler_bases": phys - emit - par,
            "physical_bases": phys, "frame_bits": fbits,
            "bits_per_nt_physical": fbits / phys,
            "bits_per_nt_emit_plus_parity": fbits / (emit + par),
            "bits_per_nt_emitted_only": fbits / emit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", default="artifacts/encoded/final500_20260830")
    ap.add_argument("--p5g", default="artifacts/mvp5g_p")
    ap.add_argument("--out", default="artifacts/mvp5g_p/tables/efficiency_comparison.json")
    args = ap.parse_args()
    legacy = legacy_table(Path(args.legacy))
    p5g = p5g_table(Path(args.p5g))
    fill = filler_decomposition(Path(args.p5g) / "baseline" / "gen_marginal_b4")

    # 同源对比：将 legacy 密度应用到 P5G source
    p5gb = p5g.get("baseline/gen_marginal_b4", {})
    latent_bytes = (p5gb.get("latent_bits") or 512) / 8.0
    same_source = {
        "p5g_latent_bytes": latent_bytes,
        "fixed_2bit_nt_for_same_latent": latent_bytes * 8 / 2.0,
        "codebook_1bit_nt_for_same_latent": latent_bytes * 8 / 1.0,
        "p5g_marginal_nt_for_same_latent": p5gb.get("dna_len_mean"),
        "ratio_p5g_over_fixed_2bit": (p5gb.get("dna_len_mean", float("nan"))
                                      / (latent_bytes * 8 / 2.0)),
        "legacy_grayscale_bytes": 1024,
        "fixed_2bit_nt_for_1024B": 1024 * 8 / 2.0,
    }
    out = {"metric": "bits_per_nt = frame_bits / dna_length", "legacy": legacy,
           "p5g": p5g, "p5g_filler_decomposition": fill, "same_source": same_source}
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))

    print("LEGACY (frame = 1046 B = 18B header + 1024B raw grayscale + 4B crc; no ECC)")
    print("%-18s %6s %8s %8s %10s %10s" % ("method", "n", "dna_nt", "frameB", "bits/nt", "payload b/nt"))
    for m, v in legacy.items():
        print("%-18s %6d %8.0f %8.0f %10.4f %10.4f" % (
            m, v["n"], v["dna_len_mean"], v["frame_bytes"],
            v["bits_per_nt_frame"], v["bits_per_nt_payload"]))
    print()
    print("P5G (frame = 91 B = 27B header + 64B VQ-VAE latent; ecc_outer=16)")
    print("%-46s %6s %9s %9s" % ("run", "n", "dna_nt", "bits/nt"))
    for m, v in sorted(p5g.items()):
        print("%-46s %6s %9.0f %9.4f" % (m, v["payloads"], v["dna_len_mean"], v["bits_per_nt_mean"]))
    print()
    print("P5G baseline filler decomposition:", json.dumps(fill, indent=1))
    print()
    print("same-source:", json.dumps(same_source, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    raise SystemExit(main())

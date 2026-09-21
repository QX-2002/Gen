#!/usr/bin/env python
"""MVP5-G-P 主对比表（spec 第 7.3 节）。"""
from __future__ import annotations

import argparse, json
from pathlib import Path


def jread(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def noise_curve(noise):
    if not noise:
        return {}
    curve = {}
    for c in noise.get("configs", []):
        if "rate" in c:
            curve.setdefault(c["config"], {})["%.4f" % c["rate"]] = c["frame_recovery"]
    return curve


ROWS = [
    ("current_lm_full_ft", "baseline/gen_marginal_b4", "baseline/lm_eval.json", None),
    ("hyenadna_medium_160k", "candidates/hyenadna_medium_160k/gen_marginal_b4",
     "candidates/hyenadna_medium_160k/lm_eval.json", "noise"),
    ("marin_dna_exp135", None, "candidates/marin_dna_exp135/lm_eval.json", None),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts/mvp5g_p")
    ap.add_argument("--out", default="artifacts/mvp5g_p/tables/main_comparison.json")
    args = ap.parse_args()
    root = Path(args.root)
    table = []
    for model, gendir, lmeval, _ in ROWS:
        row = {"model": model}
        lm = jread(root / lmeval) if lmeval else None
        if lm and "bits_per_base" in lm:
            row["ce_nat"] = lm.get("ce_nat")
            row["bits_per_base_lm"] = lm.get("bits_per_base")
            row["window"] = lm.get("window")
        if gendir:
            g = root / gendir
            s = jread(g / "summary.json")
            if s:
                row["payloads"] = s.get("payloads")
                row["frame_ok"] = s.get("frame_ok")
                row["latent_ok"] = s.get("latent_ok")
                row["bits_per_nt"] = s.get("bits_per_nt_mean")
                row["dna_len"] = s.get("dna_length_mean")
                row["gc"] = s.get("gc_mean")
                row["blocks"] = s.get("blocks_realized")
            nat = jread(g / "naturalness.json")
            if nat:
                row["k6_jsd"] = (nat.get("kmer_jsd") or {}).get("6")
                row["k8_jsd"] = (nat.get("kmer_jsd") or {}).get("8")
                row["gc_nat"] = nat.get("gc_generated")
                row["cpg_oe"] = nat.get("cpg_oe_generated")
                row["max_run"] = nat.get("homopolymer_max_run_generated")
            det = jread(g / "detectors" / "detector_summary.json")
            if det:
                for view in ("full", "data", "ecc"):
                    e = (det.get("results") or {}).get(view) or {}
                    for d in ("kmer", "mlp", "cnn"):
                        if d in e and e[d].get("test_auc") is not None:
                            row["%s_%s_auc" % (view, d)] = e[d]["test_auc"]
            noise = jread(g / "noise" / "summary.json")
            curve = noise_curve(noise)
            cfg = "raw_b4_e16"
            row["rec_1pct"] = (curve.get(cfg) or {}).get("0.0100")
            row["rec_2pct"] = (curve.get(cfg) or {}).get("0.0200")
        table.append(row)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=2, default=str))
    hdr = ["model", "ce_nat", "bits_per_base_lm", "k8_jsd", "bits_per_nt", "cnn_auc",
           "kmer_auc", "exact", "rec_1pct", "rec_2pct"]
    print(" | ".join(hdr))
    print("-" * 110)
    for r in table:
        vals = [r.get("model"), r.get("ce_nat"), r.get("bits_per_base_lm"), r.get("k8_jsd"),
                r.get("bits_per_nt"), r.get("full_cnn_auc"), r.get("full_kmer_auc"),
                ("%s/%s" % (r.get("frame_ok"), r.get("payloads"))) if r.get("payloads") else "-",
                r.get("rec_1pct"), r.get("rec_2pct")]
        print(" | ".join(("-" if v is None else (("%.4f" % v) if isinstance(v, float) else str(v)))
                         for v in vals))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

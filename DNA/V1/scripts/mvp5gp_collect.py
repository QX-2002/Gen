#!/usr/bin/env python
"""MVP5-G-P collector：将所有结果汇总为机器可读表格和 markdown 表格。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def jread(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def gen_dirs(root: Path):
    seen = []
    for base in (root / "baseline", root / "candidates"):
        if not base.is_dir():
            continue
        for sub in sorted(base.rglob("summary.json")):
            d = sub.parent
            if (d / "sequences.jsonl").is_file():
                seen.append(d)
    return seen


def model_of(summary: dict) -> str:
    m = summary.get("model") or {}
    if str(m.get("kind", "")).startswith("candidate:"):
        return str(m["kind"]).split(":", 1)[1]
    if m.get("kind") == "lm":
        return "current_lm_full_ft"
    return str(m.get("kind", "unknown"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts/mvp5g_p")
    ap.add_argument("--out-json", default="artifacts/mvp5g_p/collected_summary.json")
    ap.add_argument("--out-md", default="artifacts/mvp5g_p/tables/collected_tables.md")
    args = ap.parse_args()
    root = Path(args.root)
    collected = {"generation": {}, "naturalness": {}, "detector": {}, "noise": {},
                 "compatibility": {}, "zeroshot": {}, "portability": {}}
    for d in gen_dirs(root):
        tag = d.name
        s = jread(d / "summary.json")
        if not s:
            continue
        key = "%s|%s" % (model_of(s), s.get("calibrator"))
        collected["generation"][key] = {"dir": str(d), **s}
        nat = jread(d / "naturalness.json")
        if nat:
            collected["naturalness"][key] = nat
        det = jread(d / "detectors" / "detector_summary.json") or jread(d / "detector_summary.json")
        if det:
            collected["detector"][key] = det
        noi = (jread(d / "noise" / "summary.json")
               or jread(d.parent / "noise" / "summary.json")
               or jread(d.parent / ("noise_" + d.name) / "summary.json"))
        if noi:
            collected["noise"][key] = noi
    comp = jread(root / "candidates" / "compatibility_summary.json")
    if comp:
        collected["compatibility"] = comp
    zs = jread(root / "naturalness" / "zeroshot.json")
    if zs:
        collected["zeroshot"] = zs
    for p in sorted((root / "portability").glob("*.json")) if (root / "portability").is_dir() else []:
        collected["portability"][p.name] = jread(p)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(collected, indent=2, default=str), encoding="utf-8")

    lines = ["# MVP5-G-P collected tables", ""]
    lines += ["## Generation", "", "| model | calibrator | payloads | exact | blocks | bits/nt | len | GC |",
              "|---|---|---|---|---|---|---|---|"]
    for key, s in collected["generation"].items():
        model, cal = key.split("|", 1)
        lines.append("| %s | %s | %d | %d/%d | %s | %.4f | %.1f | %.4f |" % (
            model, cal, s.get("payloads", 0), s.get("frame_ok", 0), s.get("payloads", 0),
            s.get("blocks_realized"), s.get("bits_per_nt_mean", float("nan")),
            s.get("dna_length_mean", float("nan")), s.get("gc_mean", float("nan"))))
    lines += ["", "## Naturalness (trimmed data region)", "",
              "| model | calibrator | GC | CpG o/e | k2 JSD | k4 JSD | k6 JSD | k8 JSD | localGC std | maxrun |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for key, n in collected["naturalness"].items():
        model, cal = key.split("|", 1)
        lines.append("| %s | %s | %.4f | %.3f | %.4f | %.4f | %.4f | %.4f | %.4f | %s |" % (
            model, cal, n.get("gc_generated", float("nan")),
            n.get("cpg_oe_generated", float("nan")),
            (n.get("kmer_jsd") or {}).get("2", float("nan")),
            (n.get("kmer_jsd") or {}).get("4", float("nan")),
            (n.get("kmer_jsd") or {}).get("6", float("nan")),
            (n.get("kmer_jsd") or {}).get("8", float("nan")),
            n.get("local_gc_std_500", float("nan")),
            n.get("homopolymer_max_run_generated", "-")))
    lines += ["", "## Detector test AUC", "", "| model | calibrator | view | detector | AUC | 95% CI | len-only |",
              "|---|---|---|---|---|---|---|"]
    for key, d in collected["detector"].items():
        model, cal = key.split("|", 1)
        for view, entry in (d.get("results") or {}).items():
            meta = entry.get("_meta", {})
            for det, rep in entry.items():
                if det == "_meta":
                    continue
                ci = rep.get("auc_ci95")
                lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                    model, cal, view, det,
                    ("%.4f" % rep["test_auc"]) if rep.get("test_auc") is not None else "-",
                    ("[%.3f, %.3f]" % (ci[0], ci[1])) if ci else "-",
                    ("%.4f" % meta["length_only_auc"]) if meta.get("length_only_auc") is not None else "-"))
    lines += ["", "## Zero-shot NLL detector (evaluator model, pos vs neg)", "",
              "| evaluator | dataset | AUC | 95% CI | pos NLL | neg NLL |", "|---|---|---|---|---|---|"]
    for ev, ds in (collected.get("zeroshot") or {}).items():
        for name, rep in ds.items():
            ci = rep.get("auc_ci95")
            lines.append("| %s | %s | %.4f | %s | %.4f | %.4f |" % (
                ev, Path(name).name, rep.get("auc", float("nan")),
                ("[%.3f, %.3f]" % (ci[0], ci[1])) if ci else "-",
                rep.get("pos_nll_mean", float("nan")), rep.get("neg_nll_mean", float("nan"))))
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("collected generation=%d naturalness=%d detector=%d compat=%d" % (
        len(collected["generation"]), len(collected["naturalness"]),
        len(collected["detector"]), len(collected["compatibility"])))
    print("wrote", out_json, "and", out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

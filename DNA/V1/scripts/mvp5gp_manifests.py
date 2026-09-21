#!/usr/bin/env python
"""MVP5-G-P manifests：模型清单、baseline manifest、逐候选模型报告。"""
from __future__ import annotations

import argparse, hashlib, json, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dna_mvp.mvp5gp_models import CANDIDATES  # noqa: E402


def jread(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def dna_digest(seq_file: Path):
    h = hashlib.sha256(); n = 0
    with seq_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                h.update(json.loads(line)["dna"].encode()); h.update(b"\n"); n += 1
    return h.hexdigest(), n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts/mvp5g_p")
    args = ap.parse_args()
    root = Path(args.root)
    comp = jread(root / "candidates" / "compatibility_summary.json") or {}
    inventory = {"version": "mvp5gp_model_inventory_v1",
                 "source": "local Hugging Face cache, offline (never downloads)",
                 "note": "only causal models may be used as range-code probabilities",
                 "models": []}
    for name, spec in CANDIDATES.items():
        c = comp.get(name, {})
        entry = spec.model_card()
        entry.update({
            "loaded": bool(c.get("loaded")),
            "compatible_as_range_model": bool(c.get("compatible")),
            "loaded_parameters": c.get("parameters"),
            "detected_context_length": c.get("context_length"),
            "standard_block_context_ok": c.get("standard_block_context_ok"),
            "native_kv_cache": c.get("native_cache"),
            "checkpoint_hash": c.get("checkpoint_hash"),
            "weight_files": c.get("weight_files"),
            "incompatible_reason": c.get("incompatible_reason") or c.get("error"),
        })
        inventory["models"].append(entry)
    (root / "model_inventory.json").write_text(json.dumps(inventory, indent=2, sort_keys=True))

    # ---- 基线 manifest -------------------------------------------------
    base = root / "baseline"
    gens = {}
    for d in sorted(base.glob("*/")):
        s = jread(d / "summary.json")
        if not s or not (d / "sequences.jsonl").is_file():
            continue
        digest, n = dna_digest(d / "sequences.jsonl")
        gens[d.name] = {
            "summary": {k: s.get(k) for k in (
                "seconds", "model", "calibrator", "calibrator_hash", "vqvae_checkpoint",
                "vqvae_checkpoint_hash", "latent_coding", "pad_mode", "params",
                "payloads", "frame_ok", "latent_ok", "block_ok", "block_total",
                "bits_per_nt_mean", "dna_length_mean", "gc_mean")},
            "dna_sha256": digest, "n_sequences": n,
        }
    manifest = {
        "version": "mvp5g_p_baseline_manifest_v1",
        "protocol": "P5G codec_id=5, total=256, salt_bytes=6, ecc_outer=16 raw RS",
        "fixed_inputs": {
            "cifar_split": "test", "images": 100, "variants": 6, "image_offset": 0,
            "payload_seed": 42, "latent_coding": "raw", "pad_mode": "cycle",
            "vqvae_checkpoint": "artifacts/checkpoints/vqvae_mvp_full/best.pt",
            "vqvae_checkpoint_hash": gens.get("gen_marginal_b4", {}).get("summary", {}).get("vqvae_checkpoint_hash"),
            "lm_checkpoint": "artifacts/checkpoints/dna_lm_full_ft/best.pt",
            "lm_checkpoint_hash": "676d1ffdb1ef41dd64169336b794ec6c84fa5b18aa39306658f3f39b6e37800f",
            "negative_contig": "chr22", "negatives": 600, "negative_tolerance": 0.02,
            "detector_split": "grouped by image id and chr22 window",
        },
        "generation": gens,
        "reproduction_note": "gen_marginal_b4 DNA digest equals the MVP5-G artifact "
                             "075ad7bd7c0bd442d7b3f925d4f35609a962767dcbc167293edc05bf5389c61f",
    }
    (base / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    # ---- 逐候选模型报告文件 ---------------------------------------
    for name, spec in CANDIDATES.items():
        cdir = root / "candidates" / name
        if not cdir.is_dir():
            continue
        gens = {}
        for d in sorted(cdir.glob("*/")):
            if d.name in ("detectors", "noise", "noise_lm"):
                continue
            s = jread(d / "summary.json")
            if s:
                gens[d.name] = s
        if gens:
            (cdir / "generation_manifest.json").write_text(json.dumps(gens, indent=2, default=str))
        nat = {}
        det = {}
        noise = {}
        for d in sorted(cdir.glob("*/")):
            n = jread(d / "naturalness.json")
            if n:
                nat[d.name] = n
            dd = jread(d / "detectors" / "detector_summary.json")
            if dd:
                det[d.name] = dd
            nn = jread(d / "noise" / "summary.json")
            if nn:
                noise[d.name] = nn
        if nat:
            (cdir / "naturalness.json").write_text(json.dumps(nat, indent=2, default=str))
        if det:
            (cdir / "detector_report.json").write_text(json.dumps(det, indent=2, default=str))
        if noise:
            (cdir / "noise_report.json").write_text(json.dumps(noise, indent=2, default=str))
    # ---- 根 manifest + 聚合 detector/noise 视图 -------------------
    det_all = {}
    noise_all = {}
    port = jread(root / "portability" / "portability.json")
    for p in root.rglob("detector_summary.json"):
        det_all[str(p.parent.parent.relative_to(root))] = jread(p)
    for p in root.rglob("noise/summary.json"):
        noise_all[str(p.parent.parent.relative_to(root))] = jread(p)
    (root / "detectors").mkdir(exist_ok=True)
    (root / "detectors" / "all_detectors.json").write_text(json.dumps(det_all, indent=2, default=str))
    (root / "noise").mkdir(exist_ok=True)
    (root / "noise" / "all_noise.json").write_text(json.dumps(noise_all, indent=2, default=str))
    root_manifest = {
        "version": "mvp5g_p_manifest_v1",
        "spec": "MVP5-G-P.md",
        "report": "artifacts/experiments/MVP5-G-P_REPORT.md",
        "verdict": "NO-GO",
        "fixed_inputs": manifest["fixed_inputs"],
        "candidates": {
            name: {"role": spec.role, "repo": spec.repo, "parameters": spec.params,
                   "compatible_as_range_model": bool((comp.get(name) or {}).get("compatible"))}
            for name, spec in CANDIDATES.items()},
        "generation_datasets": sorted(gens.keys()),
        "num_generation_datasets": len(gens),
        "num_detector_reports": len(det_all),
        "num_noise_reports": len(noise_all),
        "portability": port,
    }
    (root / "manifest.json").write_text(json.dumps(root_manifest, indent=2, default=str))
    print("wrote model_inventory.json, baseline/manifest.json, manifest.json, "
          "detectors/all_detectors.json, noise/all_noise.json and per-candidate reports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

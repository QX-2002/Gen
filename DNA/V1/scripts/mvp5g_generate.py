"""MVP5-G 生成：为开发集将确定性 payload 转换为 P5G DNA。

生成供 detector 与 noise 脚本使用的实验数据集：

  * positives：编码为 P5G DNA 的 VQ-VAE latent frame（每张图像/变体一个）；
  * negatives：来自留出 contig 的、长度与 GC 匹配的 T2T 窗口；
  * sequence.jsonl / dataset.jsonl / params.json / calibrator.json / summary.json。

该脚本绝不启动训练，也绝不修改 dataset/。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml

from dna_mvp.baselines import MarkovModel
from dna_mvp.dna_lm import DNA_LM, DNALMScorer
from dna_mvp.metrics import gc_content
from dna_mvp.mvp5g_calibrator import (
    build_calibrator,
    fit_cpg_target_profile,
    fit_gc_target_profile,
)
from dna_mvp.mvp5g_codec import P5G_GLOBAL_SIZE, P5GParams
from dna_mvp.mvp5g_frame import (
    P5G_FLAG_LATENT_ENTROPY,
    empirical_entropy_bits,
    pack_p5g_frame,
    unpack_p5g_frame,
)
from dna_mvp.mvp5g_pipeline import (
    P5GRunner,
    build_latent_payloads,
    fit_latent_entropy_table,
    gc_matched_negatives,
    load_contig_sequence,
    load_reference_text,
    load_vqvae,
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model(cfg: dict, device: str, candidate: str = ""):
    kind = cfg["lm"]["kind"]
    if candidate:
        from dna_mvp.mvp5gp_models import load_candidate
        adapter, meta = load_candidate(candidate, device=device)
        meta = dict(meta)
        meta["kind"] = "candidate:" + str(candidate)
        meta["lm_kind"] = "candidate"
        return adapter, meta
    if kind == "lm":
        lm = DNA_LM.load_checkpoint(cfg["lm"]["checkpoint"], map_location="cpu").to(device).eval()
        return lm, {"kind": kind, "checkpoint": cfg["lm"]["checkpoint"],
                    "checkpoint_hash": sha256_file(cfg["lm"]["checkpoint"]),
                    "parameters": lm.parameter_count(), "config": lm.config_dict()}
    order = 6 if kind == "markov6" else 8
    seq = load_contig_sequence(cfg["calibration"]["train_contig"],
                               cfg["calibration"]["train_bases"])
    model = MarkovModel(seq, order=order)
    return model, {"kind": kind, "order": order, "train_contig": cfg["calibration"]["train_contig"],
                   "train_bases": len(seq)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mvp5g.yaml")
    ap.add_argument("--out-dir", default="artifacts/mvp5g/generation")
    ap.add_argument("--images", type=int, default=None)
    ap.add_argument("--variants", type=int, default=None)
    ap.add_argument("--blocks", type=int, default=None,
                    help="target data-chunk count; block payload is chosen to fit")
    ap.add_argument("--block-payload", type=int, default=None)
    ap.add_argument("--ecc-outer", type=int, default=None)
    ap.add_argument("--parity-modeled", action="store_true", default=None)
    ap.add_argument("--raw-parity", action="store_true")
    ap.add_argument("--latent-coding", choices=("raw", "entropy"), default=None)
    ap.add_argument("--calibrator", default=None)
    ap.add_argument("--lm-kind", choices=("lm", "markov6", "markov8"), default=None)
    ap.add_argument("--candidate", default="", help="load a pretrained candidate from mvp5gp_models")
    ap.add_argument("--negatives", type=int, default=None)
    ap.add_argument("--negative-contig", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-pad", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--pad-mode", choices=("a", "cycle"), default="cycle")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.images is not None:
        cfg["data"]["images"] = args.images
    if args.variants is not None:
        cfg["data"]["variants"] = args.variants
    if args.ecc_outer is not None:
        cfg["protocol"]["ecc_outer"] = args.ecc_outer
    if args.parity_modeled is not None:
        cfg["protocol"]["parity_modeled"] = bool(args.parity_modeled)
    if args.raw_parity:
        cfg["protocol"]["parity_modeled"] = False
    if args.latent_coding is not None:
        cfg["frame"]["latent_coding"] = args.latent_coding
    if args.calibrator is not None:
        cfg["calibration"]["kind"] = args.calibrator
    if args.lm_kind is not None:
        cfg["lm"]["kind"] = args.lm_kind
    if args.candidate:
        cfg["lm"]["kind"] = "candidate"
    if args.negatives is not None:
        cfg["detector"]["negatives"] = args.negatives
    if args.negative_contig is not None:
        cfg["detector"]["negative_contig"] = args.negative_contig
    if args.device is not None:
        cfg["device"] = args.device
    if args.batch_pad is not None:
        cfg["batch_pad"] = args.batch_pad
    if args.seed is not None:
        cfg["data"]["seed"] = args.seed

    device = cfg["device"]
    seed = int(cfg["data"]["seed"])
    batch_pad = int(cfg["batch_pad"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(seed)
    rng = random.Random(seed)

    vq = load_vqvae(cfg["vqvae"]["checkpoint"], device="cpu")
    model, model_meta = build_model(cfg, device, args.candidate)
    markov_path = cfg["lm"]["kind"] in ("markov6", "markov8")

    train_seq = None
    if markov_path:
        bundle = build_calibrator("uncalibrated_lm", dna_block_len=256)
        scorer = model
    elif cfg["calibration"]["kind"] == "uncalibrated_lm":
        bundle = build_calibrator("uncalibrated_lm", dna_block_len=256)
        scorer = DNALMScorer(model, temperature=cfg["lm"]["temperature"], device=device)
    else:
        seq = load_contig_sequence(cfg["calibration"]["train_contig"],
                                   cfg["calibration"]["train_bases"])
        train_seq = seq
        bundle = build_calibrator(
            cfg["calibration"]["kind"], model=model, sequence=seq, dna_block_len=256,
            device=device, seed=seed, sample_bases=cfg["calibration"]["sample_bases"],
            kmer_order=cfg["calibration"]["kmer_order"],
            local_window=cfg["calibration"]["local_window"],
            n_buckets=cfg["calibration"]["n_buckets"],
            profile_bins=cfg["calibration"]["profile_bins"],
            gc_strength=cfg["calibration"]["gc_strength"],
            cpg_strength=cfg["calibration"]["cpg_strength"])
        scorer = DNALMScorer(model, calibration=bundle.calibration,
                             temperature=cfg["lm"]["temperature"], device=device)

    entropy_table = None
    flags = 0
    if cfg["frame"]["latent_coding"] == "entropy":
        entropy_table = fit_latent_entropy_table(
            vq, images=cfg["latent_entropy"]["fit_images"],
            split=cfg["latent_entropy"]["fit_split"],
            total=cfg["latent_entropy"]["total"])
        flags = P5G_FLAG_LATENT_ENTROPY

    records = build_latent_payloads(vq, images=cfg["data"]["images"],
                                    variants=cfg["data"]["variants"],
                                    split=cfg["data"]["split"], seed=seed,
                                    image_offset=cfg["data"]["image_offset"])
    for rec in records:
        rec["frame"] = pack_p5g_frame(rec["latents"], image_id=rec["image_id"],
                                      nonce=rec["nonce"], flags=flags,
                                      entropy_table=entropy_table)
        rec["flags"] = flags
    frame_bytes_max = max(len(r["frame"]) for r in records)

    blocks_target = int(args.blocks) if args.blocks else 4
    if args.block_payload:
        P = int(args.block_payload)
    else:
        P = int(max(P5G_GLOBAL_SIZE, math.ceil(frame_bytes_max / max(1, blocks_target))))
    shape = P5GParams(block_payload_bytes=P, dna_block_len=4,
                      ecc_outer=cfg["protocol"]["ecc_outer"],
                      ecc_inner=cfg["protocol"]["ecc_inner"],
                      salt_bytes=cfg["protocol"]["salt_bytes"],
                      parity_modeled=bool(cfg["protocol"]["parity_modeled"]),
                      parity_dna_len=(4 if cfg["protocol"]["parity_modeled"]
                                      and cfg["protocol"]["ecc_outer"] else 0),
                      total=cfg["protocol"]["total"])

    def make_runner(b):
        return P5GRunner(model, shape, calibration=b.calibration,
                         constraint=b.constraint, device=device,
                         temperature=cfg["lm"]["temperature"], batch_pad=batch_pad,
                         batched=not markov_path, scorer=scorer, pad_mode=args.pad_mode)

    L = make_runner(bundle).fit_block_len(shape, records)
    if bundle.kind == "high_order_calibrated_lm" and train_seq is not None:
        # local-GC 动态 profile 依赖于 block 长度，而改变约束会改变输出长度，
        # 因此让两者迭代收敛。
        bins = int(cfg["calibration"]["profile_bins"])
        for _ in range(3):
            gc_profile = fit_gc_target_profile(train_seq, block_len=L, n_bins=bins, seed=seed)
            cpg_profile = fit_cpg_target_profile(train_seq, block_len=L, n_bins=bins, seed=seed)
            constraint = replace(bundle.constraint, gc_target_profile=tuple(gc_profile),
                                 cpg_target_profile=tuple(cpg_profile),
                                 target_profile_scale=max(1, int(L) // bins))
            bundle = replace(bundle, constraint=constraint, dna_block_len=int(L))
            L2 = make_runner(bundle).fit_block_len(shape, records)
            if L2 <= L:
                break
            L = L2
    params = replace(shape, dna_block_len=L)
    runner = P5GRunner(model, params, calibration=bundle.calibration,
                       constraint=bundle.constraint, device=device,
                       temperature=cfg["lm"]["temperature"], batch_pad=batch_pad,
                       batched=not markov_path, scorer=scorer, pad_mode=args.pad_mode)
    if params.ecc_outer and params.parity_modeled:
        plen = runner.fit_modeled_parity_len(params, records)
        params = replace(params, parity_dna_len=plen)

    dnas = runner.encode([r["frame"] for r in records], [r["nonce"] for r in records],
                         [r["flags"] for r in records])
    results = runner.decode(dnas)
    frame_ok = 0
    latent_ok = 0
    block_ok = 0
    block_total = 0
    seq_rows = []
    positives = []
    for rec, dna, res in zip(records, dnas, results):
        bd = params.block_dna_len
        n_sources = len(dna) // bd
        n_data_blocks = n_sources - 1
        exact = res.payload == rec["frame"]
        latent_exact = False
        if exact:
            frame_ok += 1
            try:
                frame = unpack_p5g_frame(res.payload, entropy_table=entropy_table)
                latent_exact = frame.payload == rec["latents"]
            except Exception:
                latent_exact = False
            if latent_exact:
                latent_ok += 1
        block_ok += res.recovered_blocks
        block_total += res.n_blocks
        gc = gc_content(dna)
        row = {
            "image_id": rec["image_id"], "variant": rec["variant"], "nonce": rec["nonce"],
            "group": [rec["image_id"], seed],
            "dna": dna, "length": len(dna), "gc": gc,
            "frame_bytes": len(rec["frame"]), "bits_per_nt": len(rec["frame"]) * 8 / len(dna),
            "block_count_data": n_data_blocks, "block_count_total": n_sources,
            "frame_exact": bool(exact), "latent_exact": bool(latent_exact),
            "block_recovery": res.block_recovery_rate,
            "latent_hash": hashlib.sha256(rec["latents"]).hexdigest(),
            "frame_hash": hashlib.sha256(rec["frame"]).hexdigest(),
            "frame_hex": rec["frame"].hex(), "flags": int(rec["flags"]),
            "latent_hex": rec["latents"].hex(),
        }
        seq_rows.append(row)
        positives.append({"seq": dna, "label": 1, "group": [rec["image_id"], seed],
                          "image_id": rec["image_id"], "variant": rec["variant"]})

    lengths = [r["length"] for r in seq_rows]
    gcs = [r["gc"] for r in seq_rows]
    neg_contig = cfg["detector"]["negative_contig"]
    ref = load_reference_text(neg_contig)
    negatives_rows = gc_matched_negatives(
        ref, length=int(np.median(lengths)), gcs=gcs,
        n=int(cfg["detector"]["negatives"]),
        tol=float(cfg["detector"]["negative_tolerance"]), seed=seed)
    negative_seq = [{"seq": n["seq"], "label": 0, "group": [n["contig"], n["start"]]}
                    for n in negatives_rows]

    with (out_dir / "sequences.jsonl").open("w", encoding="utf-8") as fh:
        for row in seq_rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    with (out_dir / "dataset.jsonl").open("w", encoding="utf-8") as fh:
        for row in positives + negative_seq:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    with (out_dir / "negatives.jsonl").open("w", encoding="utf-8") as fh:
        for row in negatives_rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    (out_dir / "params.json").write_text(json.dumps(params.to_dict(), indent=2), encoding="utf-8")
    bundle.save(out_dir / "calibrator.json")
    if entropy_table is not None:
        (out_dir / "latent_table.json").write_text(
            json.dumps(entropy_table.to_dict(), indent=2), encoding="utf-8")

    realized = sorted({r["block_count_data"] for r in seq_rows})
    nominal_bits = 64 * 8
    empirical_bits = empirical_entropy_bits([b for r in records for b in r["latents"]])
    summary = {
        "seconds": time.time() - t0,
        "tag": args.tag,
        "config": args.config,
        "model": model_meta,
        "calibrator": bundle.kind,
        "calibrator_hash": bundle.content_hash(),
        "vqvae_checkpoint": cfg["vqvae"]["checkpoint"],
        "vqvae_checkpoint_hash": sha256_file(cfg["vqvae"]["checkpoint"]),
        "latent_coding": cfg["frame"]["latent_coding"],
        "pad_mode": args.pad_mode,
        "latent_nominal_bits": nominal_bits,
        "latent_empirical_entropy_bits": empirical_bits,
        "latent_table_hash": None if entropy_table is None else entropy_table.content_hash(),
        "params": params.to_dict(),
        "blocks_target": blocks_target,
        "blocks_realized": realized,
        "payloads": len(seq_rows),
        "frame_ok": frame_ok, "latent_ok": latent_ok,
        "block_ok": block_ok, "block_total": block_total,
        "noiseless_exact": frame_ok == len(seq_rows),
        "bits_per_nt_mean": float(np.mean([r["bits_per_nt"] for r in seq_rows])),
        "dna_length_mean": float(np.mean(lengths)),
        "gc_mean": float(np.mean(gcs)),
        "negatives": len(negative_seq),
        "negative_contig": neg_contig,
        "negative_gc_mean": float(np.mean([n["gc"] for n in negatives_rows])),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# MVP5-G generation",
        "",
        "tag=%s model=%s calibrator=%s latent_coding=%s pad_mode=%s" % (
            args.tag, model_meta["kind"], bundle.kind, cfg["frame"]["latent_coding"],
            args.pad_mode),
        "params=%s" % json.dumps(params.to_dict(), sort_keys=True),
        "",
        "| metric | value |", "|---|---|",
        "| payloads | %d |" % len(seq_rows),
        "| noiseless frame exact | %d/%d |" % (frame_ok, len(seq_rows)),
        "| latent exact | %d/%d |" % (latent_ok, len(seq_rows)),
        "| block recovery | %d/%d |" % (block_ok, block_total),
        "| blocks realized (data) | %s |" % realized,
        "| bits/nt mean | %.4f |" % summary["bits_per_nt_mean"],
        "| DNA length mean | %.1f |" % summary["dna_length_mean"],
        "| GC mean | %.4f |" % summary["gc_mean"],
        "| negatives | %d (%s) |" % (len(negative_seq), neg_contig),
        "| latent nominal bits | %d |" % nominal_bits,
        "| latent empirical entropy bits | %.4f |" % empirical_bits,
    ]
    (out_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("generation done:", json.dumps({k: summary[k] for k in
          ("payloads", "frame_ok", "latent_ok", "blocks_realized", "bits_per_nt_mean",
           "dna_length_mean", "gc_mean")}))
    print("wrote", out_dir, "in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()

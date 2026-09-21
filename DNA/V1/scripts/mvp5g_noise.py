"""MVP5-G 噪声：在 block/ECC/P5G 变体上的替换恢复曲线。

针对每种协议变体（block 数量、外层 parity、raw 与模型编码 parity）
对生成 payload 的有界子集重新编码，按 0/0.1/0.5/1/2 百分比施加 i.i.d.
替换，并测量 frame、latent、block 级恢复率以及失败类别。图像 PSNR/SSIM
由 mvp5g_summarize.py 补充。
"""
from __future__ import annotations

import argparse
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

from dna_mvp.dna_lm import DNA_LM, DNALMScorer
from dna_mvp.mvp5g_calibrator import P5GCalibratorConfig
from dna_mvp.mvp5g_codec import P5G_GLOBAL_SIZE, P5GParams
from dna_mvp.mvp5g_frame import LatentHuffmanTable, unpack_p5g_frame
from dna_mvp.mvp5g_pipeline import P5GRunner, substitute


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generation-dir", default="artifacts/mvp5g/gen_marginal_raw")
    ap.add_argument("--lm-checkpoint", default="artifacts/checkpoints/dna_lm_full_ft/best.pt")
    ap.add_argument("--candidate", default="", help="pretrained candidate from mvp5gp_models")
    ap.add_argument("--block-axis", default="1,2,4,8")
    ap.add_argument("--block-axis-ecc", type=int, default=16)
    ap.add_argument("--ecc-axis", default="0,8,16")
    ap.add_argument("--ecc-axis-blocks", type=int, default=4)
    ap.add_argument("--parity-modes", default="raw,modeled")
    ap.add_argument("--parity-blocks", type=int, default=4)
    ap.add_argument("--parity-ecc", type=int, default=16)
    ap.add_argument("--rates", default="0,0.001,0.005,0.01,0.02")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-pad", type=int, default=32)
    ap.add_argument("--pad-mode", choices=("a", "cycle"), default="cycle")
    ap.add_argument("--out-dir", default="artifacts/mvp5g/noise")
    args = ap.parse_args()

    gen = Path(args.generation_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    base_params = P5GParams.from_dict(json.loads((gen / "params.json").read_text(encoding="utf-8")))
    bundle = P5GCalibratorConfig.load(gen / "calibrator.json")
    entropy_table = None
    tp = gen / "latent_table.json"
    if tp.is_file():
        entropy_table = LatentHuffmanTable.from_dict(json.loads(tp.read_text(encoding="utf-8")))

    rows = []
    with (gen / "sequences.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    if args.limit:
        rows = rows[: args.limit]
    records = [{"frame": bytes.fromhex(r["frame_hex"]), "nonce": int(r["nonce"]),
                "flags": int(r.get("flags", 0)), "latent_hash": r["latent_hash"]}
               for r in rows]
    max_frame = max(len(r["frame"]) for r in records)

    # ---- 构建 config 列表 -------------------------------------------
    configs = []
    seen = set()

    def add(mode, blocks, ecc):
        name = "%s_b%d_e%d" % (mode, int(blocks), int(ecc))
        if name in seen:
            return
        seen.add(name)
        configs.append({"name": name, "mode": mode, "blocks": int(blocks), "ecc": int(ecc)})

    for b in [int(x) for x in args.block_axis.split(",") if x]:
        add("raw", b, args.block_axis_ecc)
    for e in [int(x) for x in args.ecc_axis.split(",") if x]:
        add("raw", args.ecc_axis_blocks, e)
    for mode in [m for m in args.parity_modes.split(",") if m]:
        add(mode, args.parity_blocks, args.parity_ecc)

    if args.candidate:
        from dna_mvp.mvp5gp_models import load_candidate
        lm, _lm_meta = load_candidate(args.candidate, device=args.device)
    else:
        lm = DNA_LM.load_checkpoint(args.lm_checkpoint, map_location="cpu").to(args.device).eval()
    scorer = DNALMScorer(lm, calibration=bundle.calibration, device=args.device)

    rates = [float(x) for x in args.rates.split(",") if x]
    run_rows = []
    summaries = []
    for cfg in configs:
        P = int(args.block_payload) if getattr(args, "block_payload", None) else int(
            max(P5G_GLOBAL_SIZE, math.ceil(max_frame / max(1, cfg["blocks"]))))
        modeled = cfg["mode"] == "modeled"
        shape = P5GParams(block_payload_bytes=P, dna_block_len=4,
                          ecc_outer=cfg["ecc"], salt_bytes=base_params.salt_bytes,
                          parity_modeled=modeled,
                          parity_dna_len=(4 if modeled and cfg["ecc"] else 0),
                          total=base_params.total)
        runner = P5GRunner(lm, shape, calibration=bundle.calibration, constraint=bundle.constraint,
                           device=args.device, batch_pad=args.batch_pad, batched=True,
                           scorer=scorer, pad_mode=args.pad_mode)
        L = runner.fit_block_len(shape, records)
        params = replace(shape, dna_block_len=L)
        if modeled and params.ecc_outer:
            plen = runner.fit_modeled_parity_len(params, records)
            params = replace(params, parity_dna_len=plen)
        runner = P5GRunner(lm, params, calibration=bundle.calibration,
                           constraint=bundle.constraint, device=args.device,
                           batch_pad=args.batch_pad, batched=True, scorer=scorer,
                           pad_mode=args.pad_mode)
        dnas = runner.encode([r["frame"] for r in records],
                             [r["nonce"] for r in records],
                             [r["flags"] for r in records])
        clean = runner.decode(dnas)
        clean_frame = 0
        clean_latent = 0
        for rec, res in zip(records, clean):
            if res.payload == rec["frame"]:
                clean_frame += 1
                clean_latent += 1
        bd = params.block_dna_len
        realized = len(dnas[0]) // bd - 1
        bpnt = float(np.mean([len(r["frame"]) * 8 / len(d) for r, d in zip(records, dnas)]))
        cur = {"name": cfg["name"], "mode": cfg["mode"], "blocks_target": cfg["blocks"],
               "ecc_outer": cfg["ecc"], "block_payload_bytes": P, "dna_block_len": L,
               "parity_dna_len": params.parity_dna_len, "block_dna_len_total": bd,
               "blocks_realized": realized, "dna_length": len(dnas[0]),
               "bits_per_nt": bpnt, "clean_frame": clean_frame, "clean_latent": clean_latent,
               "n_payloads": len(records)}
        summaries.append(cur)
        print("config", cfg["name"], "L", L, "blocks_realized", realized,
              "bpnt", round(bpnt, 4), "clean", clean_frame, "/", len(records), flush=True)
        for rate in rates:
            seeds = [0] if rate <= 0.0 else list(range(int(args.seeds)))
            frames = []
            latents = []
            blocks = []
            failure = {}
            for s in seeds:
                rng = random.Random(1000 + s)
                noisy = [substitute(d, rate, rng)[0] for d in dnas]
                res = runner.decode(noisy)
                fr = 0
                for rec, r in zip(records, res):
                    if r.payload == rec["frame"]:
                        # 精确的 frame payload 必然携带精确的原始 latents，
                        # 因此 frame 与 latent 恢复一致。
                        fr += 1
                    for st in r.block_status:
                        if st != "ok":
                            failure[st] = failure.get(st, 0) + 1
                lt = fr
                frames.append(fr / len(records))
                latents.append(lt / len(records))
                blocks.append(float(np.mean([r.block_recovery_rate for r in res])))
                run_rows.append({"config": cfg["name"], "rate": rate, "seed": s,
                                 "frame_recovery": fr / len(records),
                                 "block_recovery": blocks[-1], "mode": cfg["mode"],
                                 "blocks_target": cfg["blocks"], "ecc_outer": cfg["ecc"]})
            agg = {"config": cfg["name"], "rate": rate,
                   "frame_recovery": float(np.mean(frames)),
                   "frame_recovery_std": float(np.std(frames)),
                   "block_recovery": float(np.mean(blocks)),
                   "failure_counts": failure}
            summaries.append(agg)
            print("  rate", rate, "frame", round(agg["frame_recovery"], 3),
                  "block", round(agg["block_recovery"], 3), flush=True)

    with (out_dir / "noise_runs.jsonl").open("w", encoding="utf-8") as fh:
        for row in run_rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(
        {"seconds": time.time() - t0, "generation_dir": str(gen), "rates": rates,
         "seeds": args.seeds, "limit": args.limit, "configs": summaries},
        indent=2), encoding="utf-8")

    curve = {}
    for row in summaries:
        if "rate" not in row:
            continue
        curve.setdefault(row["config"], {})["%.4f" % row["rate"]] = row["frame_recovery"]
    lines = ["# MVP5-G substitution recovery", "",
             "generation=%s limit=%d seeds=%d" % (gen, args.limit, args.seeds), "",
             "| config | blocks realized | ecc | bpnt | 0 | 0.1% | 0.5% | 1% | 2% |",
             "|---|---|---|---|---|---|---|---|---|"]
    for cfg in summaries:
        if "rate" in cfg:
            continue
        row = [cfg["name"], str(cfg["blocks_realized"]), str(cfg["ecc_outer"]),
               "%.4f" % cfg["bits_per_nt"]]
        for rate in rates:
            v = curve.get(cfg["name"], {}).get("%.4f" % rate)
            row.append("%.3f" % v if v is not None else "-")
        lines.append("| " + " | ".join(row) + " |")
    (out_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("noise done in", round(time.time() - t0, 1), "s")
    print("wrote", out_dir)


if __name__ == "__main__":
    main()

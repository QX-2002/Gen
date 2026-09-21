"""MVP5-G smoke：用真实的冻结模型对 1-10 张图像做端到端测试。

在进行更大规模运行前检查无噪声门限：
  * P5G frame 的 latent 精确往返；
  * payload frame 精确恢复与 latent 精确恢复；
  * CRC 能捕获静默的 frame 字节错误；
  * bits/nt 与 DNA 长度核算。

将机器可读结果写入 out dir。该脚本绝不启动完整训练，
且只读取配置指定数量的 CIFAR 图像。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from dna_mvp.dna_lm import DNA_LM, DNALMScorer
from dna_mvp.mvp5g_calibrator import build_calibrator
from dna_mvp.mvp5g_codec import (
    BatchedBlockCodec5,
    BlockCodec5,
    P5G_PROB_FLOOR,
    P5GParams,
)
from dna_mvp.mvp5g_frame import (
    P5G_FLAG_LATENT_ENTROPY,
    LatentHuffmanTable,
    empirical_entropy_bits,
    pack_p5g_frame,
    unpack_p5g_frame,
)
from dna_mvp.mvp5g_pipeline import (
    build_latent_payloads,
    encode_sources_chunked,
    fit_block_len,
    fit_latent_entropy_table,
    fit_modeled_parity_len,
    load_contig_sequence,
    load_vqvae,
)
from dna_mvp.protocol2 import BatchedStreamCodec


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vq-checkpoint", default="artifacts/checkpoints/vqvae_mvp_full/best.pt")
    ap.add_argument("--lm-checkpoint", default="artifacts/checkpoints/dna_lm_full_ft/best.pt")
    ap.add_argument("--calibrator", default="uncalibrated_lm")
    ap.add_argument("--train-contig", default="chr21")
    ap.add_argument("--images", type=int, default=3)
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--block-payload", type=int, default=32)
    ap.add_argument("--ecc-outer", type=int, default=16)
    ap.add_argument("--parity-modeled", action="store_true")
    ap.add_argument("--salt-bytes", type=int, default=6)
    ap.add_argument("--total", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--latent-coding", choices=("raw", "entropy"), default="raw")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-pad", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="artifacts/mvp5g/smoke")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    lm = DNA_LM.load_checkpoint(args.lm_checkpoint, map_location="cpu").to(args.device).eval()
    vq = load_vqvae(args.vq_checkpoint, device="cpu")
    bundle = None
    if args.calibrator != "uncalibrated_lm":
        seq = load_contig_sequence(args.train_contig, 2_000_000)
        bundle = build_calibrator(args.calibrator, model=lm, sequence=seq,
                                  dna_block_len=256, device=args.device, seed=args.seed,
                                  sample_bases=200_000)
    else:
        bundle = build_calibrator("uncalibrated_lm", dna_block_len=256)
    calibration = bundle.calibration
    constraint = bundle.constraint

    entropy_table = None
    if args.latent_coding == "entropy":
        entropy_table = fit_latent_entropy_table(vq, images=200)
    flags = P5G_FLAG_LATENT_ENTROPY if entropy_table is not None else 0

    payloads = build_latent_payloads(vq, images=args.images, variants=args.variants,
                                     seed=args.seed)
    for rec in payloads:
        rec["frame"] = pack_p5g_frame(rec["latents"], image_id=rec["image_id"],
                                      nonce=rec["nonce"], flags=flags,
                                      entropy_table=entropy_table)
        rec["flags"] = flags

    shape = P5GParams(block_payload_bytes=args.block_payload, dna_block_len=4,
                      ecc_outer=args.ecc_outer, salt_bytes=args.salt_bytes,
                      parity_modeled=args.parity_modeled,
                      parity_dna_len=(4 if args.parity_modeled and args.ecc_outer else 0),
                      total=args.total)
    L = fit_block_len(lm, calibration, constraint, shape, payloads, args.device,
                      total=args.total, batch_pad=args.batch_pad)
    params = replace(shape, dna_block_len=L)
    if params.ecc_outer and params.parity_modeled:
        plen = fit_modeled_parity_len(lm, calibration, constraint, params, payloads,
                                      args.device, total=args.total, batch_pad=args.batch_pad)
        params = replace(params, parity_dna_len=plen)

    codec = BatchedBlockCodec5(lm, params, calibration=calibration, constraint=constraint,
                               device=args.device, temperature=args.temperature,
                               batch_pad=args.batch_pad)
    dnas = codec.encode_payloads([r["frame"] for r in payloads],
                                 [r["nonce"] for r in payloads],
                                 [r["flags"] for r in payloads])
    results = codec.decode_payloads(dnas)

    frame_ok = 0
    latent_ok = 0
    block_ok = 0
    block_total = 0
    for rec, dna, res in zip(payloads, dnas, results):
        if res.payload == rec["frame"]:
            frame_ok += 1
            frame = unpack_p5g_frame(res.payload, entropy_table=entropy_table)
            if frame.payload == rec["latents"]:
                latent_ok += 1
        block_ok += res.recovered_blocks
        block_total += res.n_blocks
    bpnt = float(np.mean([len(r["frame"]) * 8 / len(d) for r, d in zip(payloads, dnas)]))
    lens = [len(d) for d in dnas]

    # 即使 DNA 能解码，CRC 也必须捕获静默的 frame 字节错误。
    silent_crc_caught = False
    try:
        bad = bytearray(payloads[0]["frame"])
        bad[10] ^= 0x01
        unpack_p5g_frame(bytes(bad), entropy_table=entropy_table)
    except Exception:
        silent_crc_caught = True

    single = BlockCodec5(DNALMScorer(lm, calibration=calibration, device=args.device,
                                     temperature=args.temperature), params, constraint=constraint)
    single_dna = single.encode_payload(payloads[0]["frame"], nonce=payloads[0]["nonce"],
                                       flags=payloads[0]["flags"])
    single_match = single_dna == dnas[0]

    summary = {
        "seconds": time.time() - t0,
        "images": args.images, "variants": args.variants, "payloads": len(payloads),
        "calibrator": args.calibrator,
        "latent_coding": args.latent_coding,
        "params": params.to_dict(),
        "frame_ok": frame_ok, "latent_ok": latent_ok,
        "block_ok": block_ok, "block_total": block_total,
        "noiseless_exact": frame_ok == len(payloads) and latent_ok == len(payloads),
        "silent_crc_caught": silent_crc_caught,
        "batched_matches_single": single_match,
        "bits_per_nt": bpnt,
        "mean_dna_length": float(np.mean(lens)),
        "dna_lengths": lens,
        "payload_bytes": int(np.mean([len(r["frame"]) for r in payloads])),
        "nominal_latent_bits": 64 * 8,
        "empirical_latent_entropy_bits": empirical_entropy_bits(
            [b for r in payloads for b in r["latents"]]),
        "hashes": {
            "lm_checkpoint": sha256_file(args.lm_checkpoint),
            "vq_checkpoint": sha256_file(args.vq_checkpoint),
            "calibrator": bundle.content_hash(),
            "params": hashlib.sha256(json.dumps(params.to_dict(), sort_keys=True).encode()).hexdigest(),
            "entropy_table": None if entropy_table is None else entropy_table.content_hash(),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# MVP5-G smoke", "",
        "images=%d variants=%d payloads=%d calibrator=%s latent_coding=%s"
        % (args.images, args.variants, len(payloads), args.calibrator, args.latent_coding),
        "",
        "| metric | value |", "|---|---|",
        "| noiseless frame exact | %d/%d |" % (frame_ok, len(payloads)),
        "| latent exact | %d/%d |" % (latent_ok, len(payloads)),
        "| block recovery | %d/%d |" % (block_ok, block_total),
        "| silent CRC caught | %s |" % silent_crc_caught,
        "| batched == single | %s |" % single_match,
        "| bits/nt | %.4f |" % bpnt,
        "| mean DNA length | %.1f |" % float(np.mean(lens)),
        "| params | %s |" % json.dumps(params.to_dict(), sort_keys=True),
    ]
    (out_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("smoke done:", json.dumps({k: summary[k] for k in
          ("frame_ok", "latent_ok", "block_ok", "block_total", "noiseless_exact",
           "silent_crc_caught", "batched_matches_single", "bits_per_nt", "mean_dna_length")}))
    print("wrote", out_dir, "in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()

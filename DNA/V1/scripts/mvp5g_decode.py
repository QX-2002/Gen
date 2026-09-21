"""MVP5-G 解码器：仅从 DNA 恢复 latent 与图像。

解码器只接收 DNA、冻结的模型以及带版本的 P5G 协议配置
（params.json、calibrator.json、latent_table.json）。它绝不读取
CIFAR 图像、sidecar payload 或 DNA 之外的长度字段。精确性依据
生成时记录的 payload 哈希进行校验，而非对照原始图像。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from dna_mvp.dna_lm import DNA_LM
from dna_mvp.mvp5g_calibrator import P5GCalibratorConfig
from dna_mvp.mvp5g_codec import BatchedBlockCodec5, P5GParams
from dna_mvp.mvp5g_frame import LatentHuffmanTable, unpack_p5g_frame
from dna_mvp.vqvae import VQVAE


def decode_image(vq: VQVAE, latents: bytes, grid: int) -> np.ndarray:
    indices = torch.tensor(list(latents), dtype=torch.long).reshape(grid, grid)
    out = vq.decode(indices)
    if out.ndim == 4:
        out = out[0, 0]
    elif out.ndim == 3:
        out = out[0]
    arr = out.detach().cpu().numpy()
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generation-dir", default="artifacts/mvp5g/generation")
    ap.add_argument("--vq-checkpoint", default="artifacts/checkpoints/vqvae_mvp_full/best.pt")
    ap.add_argument("--lm-checkpoint", default="artifacts/checkpoints/dna_lm_full_ft/best.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-pad", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    gen = Path(args.generation_dir)
    out_dir = Path(args.out_dir) if args.out_dir else gen / "decoded"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    params = P5GParams.from_dict(json.loads((gen / "params.json").read_text(encoding="utf-8")))
    bundle = P5GCalibratorConfig.load(gen / "calibrator.json")
    entropy_table = None
    table_path = gen / "latent_table.json"
    if table_path.is_file():
        entropy_table = LatentHuffmanTable.from_dict(
            json.loads(table_path.read_text(encoding="utf-8")))

    rows = []
    with (gen / "sequences.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    if args.limit:
        rows = rows[: args.limit]

    lm = DNA_LM.load_checkpoint(args.lm_checkpoint, map_location="cpu").to(args.device).eval()
    codec = BatchedBlockCodec5(lm, params, calibration=bundle.calibration,
                               constraint=bundle.constraint, device=args.device,
                               batch_pad=args.batch_pad)
    vq = VQVAE.load_checkpoint(args.vq_checkpoint, map_location="cpu").eval()

    dnas = [r["dna"] for r in rows]
    results = codec.decode_payloads(dnas)

    frame_ok = 0
    latent_ok = 0
    blocks_ok = 0
    blocks_total = 0
    latents_out = {}
    images_out = {}
    decoded_rows = []
    for i, (row, res) in enumerate(zip(rows, results)):
        blocks_ok += res.recovered_blocks
        blocks_total += res.n_blocks
        latent_hash = None
        image = None
        if res.payload:
            frame_hash = hashlib.sha256(res.payload).hexdigest()
            if frame_hash == row.get("frame_hash"):
                frame_ok += 1
            try:
                frame = unpack_p5g_frame(res.payload, entropy_table=entropy_table)
                latent_hash = hashlib.sha256(frame.payload).hexdigest()
                if latent_hash == row.get("latent_hash"):
                    latent_ok += 1
                latents_out["row_%d" % i] = np.frombuffer(frame.payload, dtype=np.uint8)
                image = decode_image(vq, frame.payload, frame.latent_grid)
                images_out["row_%d" % i] = image
            except Exception:
                latent_hash = None
        decoded_rows.append({
            "index": i, "image_id": row.get("image_id"), "variant": row.get("variant"),
            "dna_length": len(row["dna"]),
            "frame_ok": bool(latent_hash is not None and
                             hashlib.sha256(res.payload).hexdigest() == row.get("frame_hash")),
            "latent_ok": bool(latent_hash is not None and latent_hash == row.get("latent_hash")),
            "latent_hash": latent_hash, "block_recovery": res.block_recovery_rate,
        })

    with (out_dir / "decoded.jsonl").open("w", encoding="utf-8") as fh:
        for row in decoded_rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    if images_out:
        np.savez_compressed(out_dir / "recovered_images.npz", **images_out)
        np.savez_compressed(out_dir / "recovered_latents.npz", **latents_out)

    summary = {
        "seconds": time.time() - t0,
        "payloads": len(rows),
        "frame_ok": frame_ok, "latent_ok": latent_ok,
        "blocks_ok": blocks_ok, "blocks_total": blocks_total,
        "read_cifar": False,
        "params": params.to_dict(),
        "calibrator_hash": bundle.content_hash(),
        "entropy_table_hash": None if entropy_table is None else entropy_table.content_hash(),
        "lm_checkpoint": args.lm_checkpoint,
        "device": args.device,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("decode done:", json.dumps({k: summary[k] for k in
          ("payloads", "frame_ok", "latent_ok", "blocks_ok", "blocks_total")}))
    print("wrote", out_dir, "in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()

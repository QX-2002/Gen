import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""训练独立的 DNA-MVP VQ-VAE，并记录率失真（rate-distortion）指标。"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from dna_mvp.cifar import load_image_gray
from dna_mvp.metrics import psnr, ssim
from dna_mvp.vqvae import VQVAE, VQVAEConfig


def load_images(split, count, offset, cifar_dir=None):
    """加载连续的一段图像范围，每个 CIFAR batch 只读取一次。"""
    from dna_mvp.cifar import BATCH_NAMES, TEST_BATCH, load_batch, rgb_to_gray
    names = [TEST_BATCH] if split == "test" else list(BATCH_NAMES)
    images, seen = [], 0
    for name in names:
        data = load_batch(name, cifar_dir)["data"]
        for i in range(len(data)):
            if seen < offset:
                seen += 1
                continue
            if len(images) >= count:
                break
            images.append(rgb_to_gray(data[i]).astype(np.float32) / 255.0)
            seen += 1
        if len(images) >= count:
            break
    return torch.from_numpy(np.stack(images)).unsqueeze(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/vqvae.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--n-images", type=int, default=100)
    parser.add_argument("--split", default="train")
    parser.add_argument("--image-offset", type=int, default=0)
    parser.add_argument("--val-images", type=int, default=100)
    parser.add_argument("--val-offset", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--latent-size", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--output", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    max_steps = args.max_steps or int(cfg.get("max_steps", 100))
    batch_size = args.batch_size or int(cfg.get("batch_size", 16))
    lr = args.lr or float(cfg.get("learning_rate", 2e-4))
    latent_size = args.latent_size or int(cfg.get("latent_size", 8))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    out_dir = Path(args.out_dir or ("artifacts/checkpoints/vqvae_mvp" + ("_lat%d" % latent_size if latent_size != 8 else "")))
    out_dir.mkdir(parents=True, exist_ok=True)
    output = Path(args.output) if args.output else out_dir / "smoke.pt"

    images = load_images(args.split, args.n_images, args.image_offset).to(device)
    val_images = None
    if args.val_images > 0:
        val_images = load_images(args.split, args.val_images, args.val_offset).to(device)
    config = VQVAEConfig(latent_size=latent_size)
    model = VQVAE(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    log = []
    t0 = time.time()

    @torch.no_grad()
    def evaluate(source):
        model.eval()
        out = model(source)
        recon = out["reconstruction"]
        mse = float(torch.mean((recon - source) ** 2))
        idx = out["indices"]
        stats = model.codebook_stats(idx)
        first = recon[0, 0].cpu().numpy() * 255.0
        target = source[0, 0].cpu().numpy() * 255.0
        model.train()
        return {"mse": mse, "psnr": psnr(target, first), "ssim": ssim(target, first),
                "used_codes": stats["used_codes"], "dead_codes": stats["dead_codes"],
                "entropy_bits": stats["entropy_bits"]}

    for step in range(1, max_steps + 1):
        model.train()
        selection = torch.randint(0, images.shape[0], (min(batch_size, images.shape[0]),), device=device)
        batch = images[selection]
        out = model(batch)
        out["loss"].backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % args.log_interval == 0 or step == 1 or step == max_steps:
            row = {"step": step, "loss": float(out["loss"]), "recon_loss": float(out["recon_loss"]),
                   "codebook_loss": float(out["codebook_loss"]), "commitment_loss": float(out["commitment_loss"]),
                   "elapsed_sec": time.time() - t0}
            log.append(row)
            print(json.dumps(row))
    train_metrics = evaluate(images)
    val_metrics = evaluate(val_images) if val_images is not None else None
    metadata = model.save_checkpoint(output, split=args.split, n_images=args.n_images,
                                     steps=max_steps, latent_size=latent_size,
                                     train_metrics=train_metrics, val_metrics=val_metrics)
    result = {"checkpoint": str(output), "config": metadata["config"],
              "train_metrics": train_metrics, "val_metrics": val_metrics,
              "steps": max_steps, "device": device, "n_images": args.n_images,
              "trainable_parameters": int(sum(p.numel() for p in model.parameters()))}
    (out_dir / "training_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out_dir / "train_log.jsonl").open("w", encoding="utf-8") as fh:
        for row in log:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

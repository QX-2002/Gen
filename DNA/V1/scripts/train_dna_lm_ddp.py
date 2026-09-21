import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""因果 DNA LM 的分布式（DDP）训练器。

此处 DataParallel 搭配 torch.autocast 并不稳定，因为 autocast 是
线程局部的，副本线程不会继承它；DDP 为每块 GPU 运行一个进程，
各自在主线程中使用 autocast，并对梯度做 all-reduce，在 bf16 下
既正确又高效。
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from dna_mvp.contig_store import ContigStore, MemmapWindowDataset
from dna_mvp.dna_lm import VOCAB_SIZE, DNA_LM, DNA_LMConfig
from dna_mvp.scoring import evaluate_model


def lr_at(step, peak, warmup, max_steps):
    warmup = max(1, warmup)
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, max(0.0, (step - warmup) / max(1, max_steps - warmup)))
    return 0.5 * peak * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dna_lm_mvp.yaml")
    parser.add_argument("--store", required=True)
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--window", type=int, default=2048)
    parser.add_argument("--per-gpu-batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--eval-windows", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--backend", default="nccl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", local_rank))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if not torch.cuda.is_available():
        raise SystemExit("DDP trainer requires CUDA/ROCm GPUs")
    dist.init_process_group(backend=args.backend, rank=rank, world_size=world)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    is_main = rank == 0

    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    torch.manual_seed(args.seed + rank)
    model = DNA_LM(DNA_LMConfig(**cfg["model"]))
    if args.init_from:
        blob = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(blob.get("state_dict", blob))
        if is_main:
            print("initialized from", args.init_from, flush=True)
    model.to(device)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(0.9, 0.95), weight_decay=args.weight_decay)
    start_step = 0
    if args.resume_from:
        blob = torch.load(args.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(blob["state_dict"])
        optimizer.load_state_dict(blob["optimizer"])
        start_step = int(blob.get("step", 0))

    store = ContigStore(args.store)
    train_set = MemmapWindowDataset(store, "train", window=args.window)
    sampler = DistributedSampler(train_set, num_replicas=world, rank=rank,
                                 shuffle=True, drop_last=True, seed=args.seed)
    loader = DataLoader(train_set, batch_size=args.per_gpu_batch, sampler=sampler,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True,
                        persistent_workers=args.num_workers > 0)
    val_set = None
    if is_main:
        full_val = MemmapWindowDataset(store, "val", window=args.window)
        val_set = Subset(full_val, list(range(min(args.eval_windows, len(full_val)))))

    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train_log.jsonl").write_text("", encoding="utf-8")
    use_bf16 = bool(not args.no_bf16 and torch.cuda.is_bf16_supported())

    def record(row):
        if not is_main:
            return
        with (out_dir / "train_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        print(json.dumps(row, sort_keys=True), flush=True)

    def save(step):
        if not is_main:
            return
        blob = {"state_dict": model.module.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "config": model.module.config_dict()}
        torch.save(blob, str(out_dir / "latest.pt"))
        torch.save(blob, str(out_dir / ("step-%06d.pt" % step)))
        for old in sorted(out_dir.glob("step-*.pt"))[:-5]:
            try:
                old.unlink()
            except OSError:
                pass

    best_val = float("inf")
    tokens_per_step = args.per_gpu_batch * args.window * world
    step = start_step
    epoch = 0
    running = 0.0
    running_tokens = 0
    log_steps = 0
    t0 = time.time()
    while step < args.max_steps:
        sampler.set_epoch(epoch)
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            lr = lr_at(step, args.lr, args.warmup_steps, args.max_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(inputs)
                    loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                                           ignore_index=-100)
            else:
                logits = model(inputs)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                                       ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            step += 1
            log_steps += 1
            running += float(loss.detach())
            running_tokens += int(labels.numel())
            if step % args.log_interval == 0 or step == 1:
                elapsed = time.time() - t0
                mean_loss = running / max(1, log_steps)
                record({"step": step, "train_loss": mean_loss,
                        "train_ppl": math.exp(min(mean_loss, 50.0)), "lr": lr,
                        "tokens_per_sec": running_tokens * world / max(1e-9, elapsed),
                        "elapsed_sec": elapsed,
                        "gpu_mem_alloc_mb": torch.cuda.max_memory_allocated() / (1024 * 1024)})
                running = 0.0
                running_tokens = 0
                log_steps = 0
                t0 = time.time()
            if step % args.eval_interval == 0 or step == args.max_steps:
                if val_set is not None:
                    metrics = evaluate_model(model.module, val_set, batch_size=args.eval_batch_size,
                                             device=str(device), limit_batches=None)
                    record({"step": step, "val": metrics})
                    if metrics["ce_nats"] < best_val:
                        best_val = metrics["ce_nats"]
                        model.module.save_checkpoint(out_dir / "best.pt", step=step, val=metrics)
            if step % args.checkpoint_interval == 0 or step == args.max_steps:
                save(step)
            if step >= args.max_steps:
                break
        epoch += 1
    save(step)
    dist.barrier()
    if is_main:
        print(json.dumps({"steps": step, "best_val_ce": None if best_val == float("inf") else best_val,
                          "world_size": world, "per_gpu_batch": args.per_gpu_batch,
                          "tokens_per_step": tokens_per_step, "bf16": use_bf16,
                          "checkpoint": str(out_dir / "latest.pt")}, indent=2), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

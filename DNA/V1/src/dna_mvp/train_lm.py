"""独立因果 DNA 语言模型的训练循环。"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .dna_lm import VOCAB_SIZE, DNA_LM
from .dna_dataset import DNAWindowDataset
from .scoring import evaluate_model


@dataclass
class TrainConfig:
    window: int = 2048
    batch_size: int = 8
    grad_accum: int = 1
    lr: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    warmup_steps: int = 50
    max_steps: int = 200
    eval_interval: int = 50
    checkpoint_interval: int = 100
    log_interval: int = 10
    grad_clip: float = 1.0
    seed: int = 42
    bf16: bool = True
    data_parallel: bool = False
    device: str = "auto"
    max_eval_batches: Optional[int] = 8
    num_workers: int = 0
    run_name: str = "dna_lm_mvp"
    out_dir: str = "artifacts/checkpoints/dna_lm_mvp"

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.grad_accum < 1 or self.max_steps < 1:
            raise ValueError("invalid training batch/step configuration")
        if self.lr <= 0 or self.window < 2:
            raise ValueError("invalid learning rate or window")


def resolve_device(name: str = "auto") -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def lr_at(step: int, cfg: TrainConfig) -> float:
    warmup = max(1, cfg.warmup_steps)
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, cfg.max_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return 0.5 * cfg.lr * (1.0 + math.cos(math.pi * progress))


def _unwrap(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def train_lm(model: DNA_LM, train_set: DNAWindowDataset,
             val_set: Optional[DNAWindowDataset] = None, *,
             config: Optional[TrainConfig] = None,
             resume_from: Optional[str] = None) -> Dict[str, object]:
    cfg = config or TrainConfig()
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    on_cuda = device.startswith("cuda")
    if cfg.data_parallel and on_cuda and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    inner = _unwrap(model)
    inner.to(device)
    inner.train()

    decay, no_decay = [], []
    for name, param in inner.named_parameters():
        (no_decay if param.ndim < 2 else decay).append(param)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))

    start_step = 0
    if resume_from:
        blob = torch.load(resume_from, map_location=device, weights_only=False)
        inner.load_state_dict(blob["state_dict"])
        if "optimizer" in blob:
            optimizer.load_state_dict(blob["optimizer"])
        start_step = int(blob.get("step", 0))

    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    loader = torch.utils.data.DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True,
                                         generator=generator, drop_last=True,
                                         num_workers=cfg.num_workers,
                                         pin_memory=on_cuda,
                                         persistent_workers=cfg.num_workers > 0)
    use_bf16 = bool(cfg.bf16 and on_cuda and torch.cuda.is_bf16_supported())
    rows = []
    log_path.write_text("", encoding="utf-8")

    def record(row) -> None:
        rows.append(row)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        print(json.dumps(row, sort_keys=True), flush=True)

    best_val = float("inf")
    tokens_per_step = cfg.batch_size * cfg.grad_accum * cfg.window
    step = start_step
    t0 = time.time()
    running = 0.0
    running_tokens = 0
    log_steps = 0
    data_iter = iter(loader)
    while step < cfg.max_steps:
        try:
            inputs, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            inputs, labels = next(data_iter)
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        lr = lr_at(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for _ in range(cfg.grad_accum):
            if use_bf16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(inputs)
                    loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                                           ignore_index=-100)
            else:
                logits = model(inputs)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                                       ignore_index=-100)
            (loss / cfg.grad_accum).backward()
            running += float(loss.detach())
            running_tokens += int(labels.numel())
        torch.nn.utils.clip_grad_norm_(inner.parameters(), cfg.grad_clip)
        optimizer.step()
        step += 1
        log_steps += 1
        if step % cfg.log_interval == 0 or step == 1:
            elapsed = time.time() - t0
            mean_loss = running / max(1, cfg.grad_accum * log_steps)
            row = {"step": step, "train_loss": mean_loss,
                   "train_ppl": math.exp(min(mean_loss, 50.0)),
                   "lr": lr, "tokens_per_sec": running_tokens / max(1e-9, elapsed),
                   "elapsed_sec": elapsed}
            if on_cuda:
                row["gpu_mem_alloc_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)
            record(row)
            running = 0.0
            running_tokens = 0
            log_steps = 0
            t0 = time.time()
        if val_set is not None and (step % cfg.eval_interval == 0 or step == cfg.max_steps):
            metrics = evaluate_model(inner, val_set, batch_size=cfg.batch_size,
                                     device=device, limit_batches=cfg.max_eval_batches)
            record({"step": step, "val": metrics})
            if metrics["ce_nats"] < best_val:
                best_val = metrics["ce_nats"]
                inner.save_checkpoint(out_dir / "best.pt", step=step, train_config=asdict(cfg), val=metrics)
        if step % cfg.checkpoint_interval == 0 or step == cfg.max_steps:
            blob = {"state_dict": inner.state_dict(), "optimizer": optimizer.state_dict(),
                    "step": step, "config": inner.config_dict(), "train_config": asdict(cfg)}
            torch.save(blob, str(out_dir / "latest.pt"))
            torch.save(blob, str(out_dir / ("step-%06d.pt" % step)))
            snapshots = sorted(out_dir.glob("step-*.pt"))
            for old in snapshots[:-5]:
                try:
                    old.unlink()
                except OSError:
                    pass
    result = {"steps": step, "best_val_ce": None if best_val == float("inf") else best_val,
              "log": str(log_path), "checkpoint": str(out_dir / "latest.pt"),
              "device": device, "bf16": use_bf16, "tokens_per_step": tokens_per_step,
              "parameters": inner.parameter_count()}
    return result


__all__ = ["TrainConfig", "train_lm", "resolve_device", "lr_at"]

#!/usr/bin/env python
"""可行性探测：离线加载已缓存的预训练 DNA 模型，验证 P5G codec
所需的因果 next-base 契约，并 benchmark 吞吐。"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

HUB = Path.home() / ".cache" / "huggingface" / "hub"


def snap(repo: str) -> str:
    p = sorted((HUB / ("models--" + repo.replace("/", "--")) / "snapshots").glob("*"))
    return str(p[-1])


def probe_hyena(device: str) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = snap("LongSafari/hyenadna-medium-160k-seqlen-hf")
    print("hyenadna snapshot:", path, flush=True)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, local_files_only=True, torch_dtype=torch.float32)
    model.eval()
    print("config:", model.config.model_type, "vocab", model.config.vocab_size,
          "params", sum(p.numel() for p in model.parameters()), flush=True)
    for s in ("A", "C", "G", "T", "N"):
        print("  tok", s, "->", tok.convert_tokens_to_ids(s), flush=True)
    print("  bos", tok.bos_token_id, "pad", tok.pad_token_id, "eos", tok.eos_token_id, flush=True)

    model = model.to(device)
    ids = torch.tensor([[tok.convert_tokens_to_ids(c) for c in "ACGTACGT"]], device=device)
    with torch.no_grad():
        l1 = model(ids).logits.float()
        l2 = model(ids).logits.float()
    print("  logits shape", tuple(l1.shape), "deterministic", bool(torch.equal(l1, l2)), flush=True)
    p = torch.softmax(l1[0, -1, 7:11], dim=-1)
    print("  p(ACGT|ACGTACGT)=", [round(float(x), 4) for x in p], flush=True)

    # codec 使用的 single-token incremental 契约（无 native cache）
    for L in (128, 428):
        for B in (1, 64):
            x = torch.randint(0, 4, (B, L), device=device)
            torch.cuda.synchronize() if device.startswith("cuda") else None
            t0 = time.time()
            n = 5
            with torch.no_grad():
                for _ in range(n):
                    model(x)
            torch.cuda.synchronize() if device.startswith("cuda") else None
            dt = (time.time() - t0) / n
            print("  bench B=%d L=%d  %.3fs/forward" % (B, L, dt), flush=True)


def main() -> int:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    probe_hyena(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

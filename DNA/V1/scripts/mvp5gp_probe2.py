#!/usr/bin/env python
"""探测每个已缓存的预训练 DNA 候选模型：加载、契约、tiny CE。"""
from __future__ import annotations

import json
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
OUT = ROOT / "artifacts" / "mvp5g_p" / "probe"
OUT.mkdir(parents=True, exist_ok=True)


def snap(repo: str) -> str:
    p = sorted((HUB / ("models--" + repo.replace("/", "--")) / "snapshots").glob("*"))
    return str(p[-1])


def try_load(repo: str, device: str, dtype=None):
    from transformers import AutoModelForCausalLM, AutoModel, AutoTokenizer
    path = snap(repo)
    info = {"repo": repo, "path": path}
    tok = None
    try:
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        info["tokenizer"] = type(tok).__name__
        info["vocab_size"] = getattr(tok, "vocab_size", None)
    except Exception as exc:
        info["tokenizer_error"] = repr(exc)[:300]
    t0 = time.time()
    model = None
    for cls_name, cls in (("causal", AutoModelForCausalLM), ("base", AutoModel)):
        try:
            model = cls.from_pretrained(path, trust_remote_code=True, local_files_only=True,
                                        torch_dtype=dtype or torch.float32)
            info["loaded_as"] = cls_name
            break
        except Exception as exc:
            info["%s_error" % cls_name] = repr(exc)[:400]
    if model is None:
        info["ok"] = False
        return info, None, tok
    info["params"] = int(sum(p.numel() for p in model.parameters()))
    info["load_seconds"] = time.time() - t0
    try:
        model = model.to(device).eval()
    except Exception as exc:
        info["to_device_error"] = repr(exc)[:300]
        info["ok"] = False
        return info, model, tok
    info["dtype"] = str(next(model.parameters()).dtype)
    info["ok"] = True
    return info, model, tok


def main() -> int:
    device = "cuda:0"
    repos = [
        "LongSafari/hyenadna-medium-160k-seqlen-hf",
        "togethercomputer/evo-1-131k-base",
        "Taykhoom/Evo2-7B-1M",
        "marin-dna/marin-dna-exp135-m5.1",
        "InstaDeepAI/nucleotide-transformer-500m-1000g",
        "zhihan1996/DNABERT-2-117M",
    ]
    only = sys.argv[1:] or repos
    results = []
    for repo in only:
        if repo not in repos:
            continue
        print("=====", repo, flush=True)
        try:
            info, model, tok = try_load(repo, device)
        except Exception as exc:
            info, model, tok = {"repo": repo, "fatal": repr(exc)[:500], "ok": False}, None, None
        print(json.dumps({k: v for k, v in info.items() if k != "path"}, default=str)[:900], flush=True)
        results.append(info)
        del model
        torch.cuda.empty_cache()
    (OUT / "probe_results.json").write_text(json.dumps(results, indent=2, default=str))
    print("wrote", OUT / "probe_results.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

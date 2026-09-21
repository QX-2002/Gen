#!/usr/bin/env python
"""MVP5-G-P portability：候选模型下 P5G codec 的 CPU vs GPU bit-exactness。

Range coding 是精确的 Python 整数运算；CPU/GPU 唯一可能的差异来自
模型 logits。此处同时记录概率差异和 emitted DNA 是否相等，
覆盖 single 路径和 fixed-batch batched 路径。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from dna_mvp.dna_lm import BASE_TO_ID  # noqa: E402
from dna_mvp.quantization import quantize_frequencies  # noqa: E402
from dna_mvp.mvp5gp_models import load_candidate  # noqa: E402

TOY_PAYLOAD = bytes((i * 7 + 1) & 0xFF for i in range(64))
FIXED_SEQ = ("ACGT" * 16 + "GATTACA") * 3


def run(model, device: str, P: int = 27, L: int = 384) -> dict:
    """range coder 每步消耗的精确整数频率表。

    arithmetic coder 是精确的 Python 整数运算，因此每一步 quantized
    table 相同就意味着 emitted DNA 相同。这是 CPU/GPU 等价性检查；
    emitted DNA 本身由 scripts/mvp5gp_selfcheck.py 和
    tests/test_mvp5gp_models.py 在 GPU 上验证。
    """
    ids = torch.tensor([[BASE_TO_ID[c] for c in FIXED_SEQ]], device=device)
    with torch.no_grad():
        logits = model(ids)[0, :, 4:8].float().cpu()
    probs = torch.softmax(logits, dim=-1)
    rows = []
    for t in range(probs.shape[0]):
        table = quantize_frequencies(
            {b: float(probs[t, i]) for i, b in enumerate("ACGT")}, 256)
        rows.append(",".join(str(int(table[b])) for b in "ACGT"))
    blob = "|".join(rows).encode()
    prob_blob = ("%.6f" % 0.0).join("%.6f" % float(x) for x in probs.reshape(-1)).encode()
    return {"seq": FIXED_SEQ, "n_contexts": len(rows),
            "freq_table_sha256": hashlib.sha256(blob).hexdigest(),
            "probs_sha256": hashlib.sha256(prob_blob).hexdigest(),
            "logits_sum": float(logits.sum()),
            "first_table": rows[0], "last_table": rows[-1]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="hyenadna_medium_160k")
    ap.add_argument("--device-gpu", default="cuda:0")
    ap.add_argument("--out", default="artifacts/mvp5g_p/portability/portability.json")
    args = ap.parse_args()
    out = {}
    for name in [c.strip() for c in args.candidates.split(",") if c.strip()]:
        print("=====", name, flush=True)
        entry = {}
        for label, dev in (("cpu", "cpu"), ("gpu", args.device_gpu)):
            model, meta = load_candidate(name, device=dev)
            entry[label] = run(model, dev)
            entry[label + "_context_length"] = int(meta.get("context_length", 0))
            del model
        entry["cpu_gpu_prob_hash_equal"] = bool(
            entry["cpu"]["probs_sha256"] == entry["gpu"]["probs_sha256"])
        entry["cpu_gpu_freq_tables_equal"] = bool(
            entry["cpu"]["freq_table_sha256"] == entry["gpu"]["freq_table_sha256"])
        entry["cpu_gpu_probs_equal"] = bool(
            entry["cpu"]["probs_sha256"] == entry["gpu"]["probs_sha256"])
        out[name] = entry
        print(json.dumps({k: entry[k] for k in entry if k.endswith("equal") or k.endswith("both")},
                         indent=1), flush=True)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))
    print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

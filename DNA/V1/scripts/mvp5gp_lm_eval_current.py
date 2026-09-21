#!/usr/bin/env python
"""MVP5-G-P：用完全相同的协议评估当前的 10.6M T2T DNA LM。"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from dna_mvp.dna_lm import DNA_LM  # noqa: E402
from dna_mvp.mvp5g_pipeline import load_contig_sequence  # noqa: E402
from dna_mvp.mvp5gp_eval import lm_eval  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/dna_lm_full_ft/best.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--n-windows", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chr22-bases", type=int, default=2_000_000)
    ap.add_argument("--out", default="artifacts/mvp5g_p/baseline/lm_eval.json")
    args = ap.parse_args()
    model = DNA_LM.load_checkpoint(args.checkpoint, map_location="cpu").to(args.device).eval()
    seq = load_contig_sequence("chr22", args.chr22_bases)
    t0 = time.time()
    res = lm_eval(model, seq, window=args.window, n_windows=args.n_windows,
                  batch_size=args.batch_size, device=args.device)
    res.update({"model": "current_lm_full_ft", "checkpoint": args.checkpoint,
                "parameters": model.parameter_count(), "seconds": time.time() - t0})
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

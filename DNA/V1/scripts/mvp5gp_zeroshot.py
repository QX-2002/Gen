#!/usr/bin/env python
"""MVP5-G-P zero-shot NLL detector：预训练模型是否认为生成的 DNA
比匹配的 chr22 负样本更不自然？这里仅用作 evaluator 角色；
这些模型绝不作为 range probability 使用。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from dna_mvp.mvp5gp_eval import zero_shot_detector  # noqa: E402
from dna_mvp.mvp5gp_models import load_candidate  # noqa: E402


def load_rows(path: Path, limit: int):
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    pos = [r["seq"] for r in rows if int(r["label"]) == 1][:limit]
    neg = [r["seq"] for r in rows if int(r["label"]) == 0][:limit]
    return pos, neg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--evaluators", default="hyenadna_medium_160k,marin_dna_exp135")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--max-windows", type=int, default=16,
                    help="score at most this many windows per sequence (0 = all)")
    ap.add_argument("--out", default="artifacts/mvp5g_p/naturalness/zeroshot.json")
    args = ap.parse_args()
    datasets = {}
    for d in args.datasets:
        p = Path(d) / "dataset.jsonl"
        if p.is_file():
            datasets[str(Path(d))] = load_rows(p, args.limit)
    results = {}
    for ev in [x.strip() for x in args.evaluators.split(",") if x.strip()]:
        print("===== evaluator", ev, flush=True)
        model, meta = load_candidate(ev, device=args.device)
        ctx = int(meta.get("context_length", 512))
        window = int(min(args.window, ctx)) if ctx else args.window
        results[ev] = {}
        for name, (pos, neg) in datasets.items():
            rep = zero_shot_detector(model, pos, neg, window=window,
                                     batch_size=args.batch_size, device=args.device,
                                     max_windows=args.max_windows)
            results[ev][name] = rep
            print("  %-55s AUC=%.4f CI=%s pos=%.4f neg=%.4f" % (
                name, rep["auc"], rep["auc_ci95"], rep["pos_nll_mean"],
                rep["neg_nll_mean"]), flush=True)
        del model
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

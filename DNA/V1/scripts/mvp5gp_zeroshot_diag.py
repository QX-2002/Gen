#!/usr/bin/env python
"""MVP5-G-P 诊断：marin zero-shot NLL 的方向是否可信？

zero-shot detector 给生成 DNA 打了比真实 chr22 负样本 *更高* 的自然度
（AUC 0.36/0.23）。本脚本区分三种解释：

1. evaluator bias —— 比较真实 chr22 vs 真实 chr21，以及 chr22 内部
   GC-matched 两半的 real-vs-real；有效的 NLL detector 应给出 AUC ~ 0.5；
2. GC / complexity bias —— 比较低 GC vs 高 GC 的 chr22 window；
3. cycle-filler artifact —— decoder 不可见的尾部重复 emitted head，
   DNA LM 会觉得容易，因此也对 trimmed data region 打分。
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from dna_mvp.metrics import gc_content  # noqa: E402
from dna_mvp.mvp5g_pipeline import gc_matched_negatives, load_reference_text  # noqa: E402
from dna_mvp.mvp5gp_eval import roc_auc, bootstrap_auc_ci, sequence_nll  # noqa: E402
from dna_mvp.mvp5gp_models import load_candidate  # noqa: E402
from mvp5g_summarize import trim_cycle_pad  # noqa: E402


def jread(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def read_seqs(path: Path, field: str):
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line)[field])
    return out


def trim_blocks(dna: str, params: dict) -> str:
    L = int(params.get("dna_block_len") or 0)
    B = int(params.get("block_dna_len_total") or 0)
    if L <= 0 or B <= 0:
        return dna
    parts = []
    for i in range(len(dna) // B):
        blk = dna[i * B:(i + 1) * B]
        parts.append(trim_cycle_pad(blk[:L]) + blk[L:])
    return "".join(parts)


def plain_windows(ref: str, L: int, n: int, seed: int):
    n_win = len(ref) // L
    starts = np.arange(n_win) * L
    rng = np.random.default_rng(seed)
    rng.shuffle(starts)
    seqs = [ref[int(s):int(s) + L] for s in starts[:n]]
    return seqs, [gc_content(s) for s in seqs]


def matched_from(ref: str, gc_targets, L: int, seed: int, tol: float = 0.03):
    rows = gc_matched_negatives(ref, length=L, gcs=list(gc_targets), n=len(gc_targets),
                                tol=tol, seed=seed)
    return [r["seq"] for r in rows], [r["gc"] for r in rows]


def score(model, seqs, window, batch, device, max_windows):
    return sequence_nll(model, list(seqs), window=window, batch_size=batch, device=device,
                        max_windows=max_windows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="artifacts/mvp5g_p/baseline/gen_marginal_b4")
    ap.add_argument("--evaluators", default="marin_dna_exp135")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--max-windows", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    ds = Path(args.dataset)
    params = jread(ds / "params.json") or {}
    pos_full = read_seqs(ds / "sequences.jsonl", "dna")[:args.limit]
    neg = [r["seq"] for r in (jread(ds / "negatives.jsonl") or [])][:args.limit]
    if not neg:
        neg = read_seqs(ds / "negatives.jsonl", "seq")[:args.limit]
    pos_trim = [trim_blocks(d, params) for d in pos_full]
    L = int(np.median([len(d) for d in pos_full]))
    L_trim = int(np.median([len(d) for d in pos_trim]))
    ref22 = load_reference_text("chr22")
    ref21 = load_reference_text("chr21")

    # 在原始 reference 上的 real-vs-real 对照
    natA, gcA = plain_windows(ref22, L, max(40, len(pos_full) // 2), args.seed)
    natB, _ = matched_from(ref22, gcA, L, args.seed + 1)
    nat21, _ = matched_from(ref21, gcA, L, args.seed + 2)
    low_hi, gcs_hi = plain_windows(ref22, L, max(40, len(pos_full)), args.seed + 3)
    order = np.argsort(gcs_hi)
    q = max(10, len(order) // 4)
    low_gc = [low_hi[i] for i in order[:q]]
    high_gc = [low_hi[i] for i in order[-q:]]
    # 与 trimmed 正样本长度匹配的负样本，用于 trimmed 对比
    trim_targets = [gc_content(s) for s in pos_trim]
    neg_trim, _ = matched_from(ref22, trim_targets, L_trim, args.seed + 4)

    window = 512
    out = {"dataset": str(ds), "L": L, "L_trim": L_trim,
           "n_pos": len(pos_full), "n_neg": len(neg),
           "pos_gc_mean": float(np.mean([gc_content(s) for s in pos_full])),
           "pos_trim_gc_mean": float(np.mean([gc_content(s) for s in pos_trim])),
           "neg_gc_mean": float(np.mean([gc_content(s) for s in neg])),
           "evaluators": {}}
    for name in [x.strip() for x in args.evaluators.split(",") if x.strip()]:
        print("===== evaluator", name, flush=True)
        if name == "current_lm_full_ft":
            from dna_mvp.dna_lm import DNA_LM
            model = DNA_LM.load_checkpoint("artifacts/checkpoints/dna_lm_full_ft/best.pt",
                                           map_location="cpu").to(args.device).eval()
            meta = {"context_length": model.config.context_length}
        else:
            model, meta = load_candidate(name, device=args.device)
        ctx = int(meta.get("context_length", 512))
        w = int(min(window, ctx)) if ctx else window
        S = score
        pf = S(model, pos_full, w, args.batch_size, args.device, args.max_windows)
        pt = S(model, pos_trim, w, args.batch_size, args.device, args.max_windows)
        ng = S(model, neg, w, args.batch_size, args.device, args.max_windows)
        ngt = S(model, neg_trim, w, args.batch_size, args.device, args.max_windows)
        a = S(model, natA, w, args.batch_size, args.device, args.max_windows)
        b = S(model, natB, w, args.batch_size, args.device, args.max_windows)
        c21 = S(model, nat21, w, args.batch_size, args.device, args.max_windows)
        lo = S(model, low_gc, w, args.batch_size, args.device, args.max_windows)
        hi = S(model, high_gc, w, args.batch_size, args.device, args.max_windows)
        entry = {
            "window": w,
            "natA_vs_natB_auc": roc_auc(a, b),
            "chr22_vs_chr21_auc": roc_auc(a, c21),
            "lowGC_vs_highGC_auc": roc_auc(lo, hi),
            "pos_full_vs_neg_auc": roc_auc(pf, ng),
            "pos_full_vs_neg_ci95": list(bootstrap_auc_ci(pf, ng, seed=args.seed)),
            "pos_trim_vs_negtrim_auc": roc_auc(pt, ngt),
            "pos_trim_vs_negtrim_ci95": list(bootstrap_auc_ci(pt, ngt, seed=args.seed)),
            "nll_real_chr22": float(np.mean(a)), "nll_real_chr21": float(np.mean(c21)),
            "nll_real_lowGC": float(np.mean(lo)), "nll_real_highGC": float(np.mean(hi)),
            "nll_pos_full": float(np.mean(pf)), "nll_pos_trim": float(np.mean(pt)),
            "nll_neg": float(np.mean(ng)), "nll_neg_trim": float(np.mean(ngt)),
        }
        out["evaluators"][name] = entry
        print(json.dumps(entry, indent=1), flush=True)
        del model
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2, default=str))
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

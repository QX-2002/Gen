#!/usr/bin/env python
"""MVP5-G-P Phase 1：候选模型兼容性 + held-out chr22 LM 评估。

对每个已缓存候选模型，检查 P5G codec 所需的严格因果契约
（确定性的 next-base logits、四个非负概率、total=256 时无零频率、
bit-exact toy range roundtrip），随后在 held-out chr22 上测量
teacher-forced CE / bits-per-base / perplexity / accuracy。
Masked/encoder 模型仅记录为 evaluator-only，绝不作为 range
probability model 使用。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dna_mvp.dna_lm import BASE_TO_ID, DNALMScorer  # noqa: E402
from dna_mvp.mvp5g_codec import BlockCodec5, P5GParams  # noqa: E402
from dna_mvp.mvp5g_pipeline import load_contig_sequence  # noqa: E402
from dna_mvp.mvp5gp_eval import lm_eval  # noqa: E402
from dna_mvp.mvp5gp_models import CANDIDATES, load_candidate  # noqa: E402
from dna_mvp.quantization import quantize_frequencies  # noqa: E402

STD_BLOCK_LEN = 364  # 当前 LM 下的 P5G 4-block 布局


def jsonable(obj):
    try:
        json.dumps(obj)
        return obj
    except TypeError:
        return str(obj)


def contract_checks(model, meta, device: str) -> dict:
    out = {}
    seq = "ACGT" * 5 + "TTGCA"
    ids = torch.tensor([[BASE_TO_ID[c] for c in seq]], device=device)
    with torch.no_grad():
        a = model(ids)[0]
        b = model(ids)[0]
    out["deterministic"] = bool(torch.equal(a, b))
    probs = torch.softmax(a[:, 4:8].float(), dim=-1)
    out["prob_nonneg"] = bool((probs >= 0).all().item())
    out["prob_sum_max_err"] = float((probs.sum(-1) - 1).abs().max().item())
    out["n_significant_freq_errors"] = 0
    for ctx in ("", "A", "ACGT", "ACGT" * 4, "TTTTT"):
        p = probs[min(len(ctx), probs.shape[0] - 1)].tolist() if ctx else probs[0].tolist()
        table = quantize_frequencies(dict(zip("ACGT", p)), 256)
        if any(table[b] <= 0 for b in "ACGT"):
            out["n_significant_freq_errors"] += 1
    cache = None
    inc = []
    with torch.no_grad():
        for t in range(ids.shape[1]):
            lg, cache = model(ids[:, t:t + 1], cache=cache, use_cache=True)
            inc.append(lg[0, -1, 4:8].float())
    inc = torch.stack(inc)
    out["forced_vs_incremental_max_prob_diff"] = float(
        (torch.softmax(inc, dim=-1) - probs).abs().max().item())
    return out


def toy_roundtrip(model, device: str, P: int = 27, L: int = 512) -> dict:
    params = P5GParams(block_payload_bytes=P, dna_block_len=L, ecc_outer=16, total=256)
    payload = bytes((i * 7 + 1) & 0xFF for i in range(64))
    scorer = DNALMScorer(model, temperature=1.0, device=device)
    codec = BlockCodec5(scorer, params, pad_mode="cycle")
    dna = codec.encode_payload(payload, nonce=42)
    res = codec.decode_payload(dna)
    return {"single_exact": bool(res.payload == payload), "single_len": len(dna),
            "preamble_ok": bool(res.preamble_ok), "block_recovery": float(res.block_recovery_rate)}


def evaluate_candidate(name: str, device: str, sequence: str, *, window: int,
                       n_windows: int, batch_size: int, out_dir: Path) -> dict:
    cdir = out_dir / name
    cdir.mkdir(parents=True, exist_ok=True)
    spec = CANDIDATES[name]
    comp = {"name": name, "role": spec.role, "started": time.time()}
    try:
        model, meta = load_candidate(name, device=device)
    except Exception as exc:
        comp.update({"loaded": False, "compatible": False,
                     "error": repr(exc)[:500],
                     "traceback": traceback.format_exc()[-1500:]})
        (cdir / "compatibility.json").write_text(json.dumps(comp, indent=2, default=jsonable))
        return comp

    (cdir / "model_card.json").write_text(json.dumps(meta["model_card"], indent=2, sort_keys=True))
    (cdir / "checkpoint_hash.txt").write_text(str(meta["checkpoint_hash"]) + "\n")
    comp.update({"loaded": True, "parameters": meta["parameters"],
                 "checkpoint_hash": meta["checkpoint_hash"], "dtype": meta["dtype"],
                 "weight_files": meta["weight_files"], "model_card": meta["model_card"]})
    comp["compatible"] = bool(spec.role == "causal")
    if spec.role != "causal":
        comp["incompatible_reason"] = "masked_or_encoder_model_evaluator_only"
        comp["evaluator_only"] = True
        (cdir / "lm_eval.json").write_text(json.dumps(
            {"note": "masked/encoder model: not a causal next-base model, so no "
                     "causal CE is measurable; reserved for additional evaluator "
                     "experiments only"}, indent=2))
        (cdir / "compatibility.json").write_text(json.dumps(comp, indent=2, default=jsonable))
        return comp

    try:
        checks = contract_checks(model, meta, device)
        comp.update(checks)
    except Exception as exc:
        comp["contract_error"] = repr(exc)[:400]
        comp["compatible"] = False
    try:
        comp.update(toy_roundtrip(model, device))
    except Exception as exc:
        comp["toy_error"] = repr(exc)[:400]
        comp["single_exact"] = False
    ctx = int(meta.get("context_length", spec.context_length))
    comp["context_length"] = ctx
    comp["standard_block_context_ok"] = bool(ctx >= STD_BLOCK_LEN)
    comp["native_cache"] = bool(meta.get("native_cache", False))
    try:
        evalres = lm_eval(model, sequence, window=window, n_windows=n_windows,
                          batch_size=batch_size, device=device)
        (cdir / "lm_eval.json").write_text(json.dumps(evalres, indent=2))
        comp["lm_eval"] = evalres
    except Exception as exc:
        comp["lm_eval_error"] = repr(exc)[:400]
    comp["seconds"] = time.time() - comp.pop("started")
    (cdir / "compatibility.json").write_text(json.dumps(comp, indent=2, default=jsonable))
    return comp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=",".join(CANDIDATES.keys()))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="artifacts/mvp5g_p/candidates")
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--n-windows", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chr22-bases", type=int, default=2_000_000)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq = load_contig_sequence("chr22", args.chr22_bases)
    results = {}
    for name in [c.strip() for c in args.candidates.split(",") if c.strip()]:
        print("=====", name, flush=True)
        res = evaluate_candidate(name, args.device, seq, window=args.window,
                                 n_windows=args.n_windows, batch_size=args.batch_size,
                                 out_dir=out_dir)
        results[name] = res
        print(json.dumps({k: res.get(k) for k in (
            "loaded", "compatible", "parameters", "context_length", "single_exact",
            "forced_vs_incremental_max_prob_diff", "standard_block_context_ok",
            "lm_eval", "incompatible_reason", "error")}, default=jsonable), flush=True)
        for _k in ("model_card", "weight_files", "checkpoint_hash"):
            results[name].pop(_k, None)
    (out_dir / "compatibility_summary.json").write_text(
        json.dumps(results, indent=2, default=jsonable), encoding="utf-8")
    print("wrote", out_dir / "compatibility_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

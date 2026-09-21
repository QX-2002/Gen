#!/usr/bin/env python
"""Adapter 自检：契约、teacher-forced vs incremental、toy roundtrip。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from dna_mvp.dna_lm import DNALMScorer, BASE_TO_ID  # noqa: E402
from dna_mvp.mvp5g_codec import BatchedBlockCodec5, BlockCodec5, P5GParams  # noqa: E402
from dna_mvp.mvp5gp_models import load_candidate  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.manual_seed(0)
    t0 = time.time()
    model, meta = load_candidate(args.candidate, device=args.device)
    print("loaded", args.candidate, "params", meta["parameters"], "in %.1fs" % (time.time() - t0), flush=True)
    out = {"candidate": args.candidate, "meta": meta, "checks": {}}

    seq = "ACGT" * 8 + "ACGTACGTAA"
    ids = torch.tensor([[BASE_TO_ID[c] for c in seq]], device=args.device)
    with torch.no_grad():
        full = model(ids)[0]  # (L, 9)
    probs_full = torch.softmax(full[:, 4:8].float(), dim=-1)
    det = True
    with torch.no_grad():
        full2 = model(ids)[0]
    det = bool(torch.equal(full, full2))
    out["checks"]["deterministic"] = det
    out["checks"]["logit_shape"] = list(full.shape)
    out["checks"]["prob_sum_max_err"] = float((probs_full.sum(-1) - 1).abs().max())

    # incremental 契约：codec 每次带 cache 送入一个 token
    cache = None
    inc = []
    with torch.no_grad():
        for t in range(ids.shape[1]):
            logits, cache = model(ids[:, t:t + 1], cache=cache, use_cache=True)
            inc.append(logits[0, -1, 4:8].float())
    inc = torch.stack(inc)
    p_inc = torch.softmax(inc, dim=-1)
    diff = (p_inc - probs_full).abs().max().item()
    out["checks"]["forced_vs_incremental_max_prob_diff"] = float(diff)
    if getattr(model, "native_cache", False):
        from dna_mvp.mvp5gp_models import HFDNAAdapter
        rc = HFDNAAdapter(model.hf, model.base_ids, model.config.context_length,
                          native_cache=False)
        cache2 = None
        inc2 = []
        with torch.no_grad():
            for t in range(ids.shape[1]):
                lg, cache2 = rc(ids[:, t:t + 1], cache=cache2, use_cache=True)
                inc2.append(lg[0, -1, 4:8].float())
        inc2 = torch.stack(inc2)
        out["checks"]["native_vs_recompute_max_prob_diff"] = float(
            (torch.softmax(inc, dim=-1) - torch.softmax(inc2, dim=-1)).abs().max())

    # 单序列 codec 路径
    P, L = 27, 256
    params = P5GParams(block_payload_bytes=P, dna_block_len=L, ecc_outer=16, total=256)
    payload = bytes((i * 7 + 1) & 0xFF for i in range(64))
    scorer = DNALMScorer(model, temperature=1.0, device=args.device)
    single = BlockCodec5(scorer, params, pad_mode="cycle")
    dna1 = single.encode_payload(payload, nonce=42)
    res1 = single.decode_payload(dna1)
    out["checks"]["single_exact"] = bool(res1.payload == payload)
    out["checks"]["single_len"] = len(dna1)

    # 使用 fixed-batch wrapper 的 batched 路径
    batched = BatchedBlockCodec5(model, params, device=args.device, batch_pad=4,
                                 pad_mode="cycle")
    dnas = batched.encode_payloads([payload] * 3, [42, 43, 44])
    resb = batched.decode_payloads(dnas)
    out["checks"]["batched_exact"] = all(r.payload == payload for r in resb)
    out["checks"]["batched_len"] = len(dnas[0])
    out["checks"]["single_vs_batched_same_dna"] = bool(dnas[0] == dna1)
    out["checks"]["seconds"] = time.time() - t0
    print(json.dumps(out["checks"], indent=1), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

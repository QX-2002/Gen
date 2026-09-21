#!/usr/bin/env python
"""一个带完整插桩、可复现的 P5G worked example（image 0，variant 0）。"""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from dna_mvp.baselines import BASES
from dna_mvp.dna_lm import DNA_LM, DNALMScorer
from dna_mvp.mvp5g_calibrator import P5GCalibratorConfig
from dna_mvp.mvp5g_codec import (BlockCodec5, P5GParams, bases_to_bytes, bytes_to_bases,
                                 P5G_GLOBAL, P5G_BLOCK_HEADER, apply_prob_floor)
from dna_mvp.mvp5g_frame import pack_p5g_frame
from dna_mvp.mvp5g_pipeline import build_latent_payloads, load_vqvae
from dna_mvp.quantization import quantize_frequencies
from dna_mvp.softconstraint import adjust_probabilities
from dna_mvp.protocol2 import tail_frequencies
from dna_mvp.ecc import rs_short_encode

BASE = Path("artifacts/mvp5g_p/baseline/gen_marginal_b4")
params = P5GParams.from_dict(json.loads((BASE / "params.json").read_text()))
bundle = P5GCalibratorConfig.load(BASE / "calibrator.json")
vq = load_vqvae("artifacts/checkpoints/vqvae_mvp_full/best.pt", device="cpu")
lm = DNA_LM.load_checkpoint("artifacts/checkpoints/dna_lm_full_ft/best.pt", map_location="cpu")
lms = DNALMScorer(lm, calibration=bundle.calibration, temperature=1.0, device="cpu")
codec = BlockCodec5(lms, params, constraint=bundle.constraint, pad_mode="cycle")

rec = build_latent_payloads(vq, images=1, variants=1, split="test", seed=42, image_offset=0)[0]
frame = pack_p5g_frame(rec["latents"], image_id=rec["image_id"], nonce=rec["nonce"], flags=0)
sources, n_data = codec.build_sources(frame, nonce=rec["nonce"], flags=0)
print("latents(hex):", rec["latents"].hex())
print("frame_len:", len(frame), "frame_hex:", frame.hex())
print("n_data_blocks:", n_data, "n_sources:", len(sources))
print("preamble_source_hex:", sources[0].hex())
print("data0_source_hex:", sources[1].hex())
print("params:", json.dumps(params.to_dict()))

def trace_table(context, limit):
    raw = lms.probabilities(context)
    if not isinstance(raw, dict):
        raw = dict(zip(BASES, raw))
    adj = adjust_probabilities(dict(raw), context, bundle.constraint)
    adj = apply_prob_floor(adj, codec.prob_floor)
    return raw, adj, quantize_frequencies(adj, params.total)

def trace_encode(raw_bytes, out_len, limit=10):
    bits = 8 * len(raw_bytes); x = int.from_bytes(raw_bytes, "big")
    lo, hi = 0, 1 << bits; prefix = ""; out = []; trace = []
    while hi - lo > 1:
        width = hi - lo
        if width <= params.total:
            table, local_total = tail_frequencies(width)
            rp = cp = None
        else:
            rp, cp, table = trace_table(prefix, limit)
            local_total = params.total
        cursor = 0; found = None
        for b in BASES:
            nxt = cursor + table[b]
            if table[b]:
                clo = lo + (width * cursor) // local_total
                chi = lo + (width * nxt) // local_total
                if clo <= x < chi:
                    found = (b, clo, chi, cursor, nxt); break
            cursor = nxt
        b, lo, hi, cur, nxt = found
        out.append(b); prefix += b
        if len(trace) < limit:
            trace.append({"step": len(trace), "ctx": prefix[:-1][-12:] or "(empty)",
                          "raw": [round(float(rp[k]), 6) for k in BASES] if rp else None,
                          "cal": [round(float(cp[k]), 6) for k in BASES] if cp else None,
                          "freq": {k: int(table[k]) for k in BASES},
                          "width": width, "local_total": local_total,
                          "cursor": cur, "next": nxt,
                          "chosen": b, "lo": lo, "hi": hi})
    return "".join(out), trace, (lo, hi)

data0, tr, (lo, hi) = trace_encode(sources[1], params.dna_block_len)
print()
print("=== first 10 range-coder steps of data block 0 ===")
for row in tr:
    print(json.dumps(row))
print()
emit0 = codec.encode_source(sources[1])
print("data0_emitted_bases:", len(data0), "padded_block_len:", len(emit0),
      "filler_bases:", len(emit0) - len(data0))
print("data0_first80:", data0[:80])
print("trace_matches_encoder:", emit0[:len(data0)] == data0)
print("data0_decodes_to_source:", codec.decode_source(emit0) == sources[1])
print("calibration global_gc:", bundle.calibration.global_gc,
      "components:", bundle.calibration.components,
      "kmer_entries:", len(bundle.calibration.kmer),
      "dinuc_entries:", len(bundle.calibration.dinuc))
cal_step = next((r for r in tr if r["ctx"] and len(r["ctx"]) >= 6 and r["raw"] != r["cal"]), None)
if cal_step is not None:
    print("calibration_effect_example:", json.dumps(cal_step))
print("per_block_emitted:", end=" ")
for i, s in enumerate(sources):
    em, _, _ = trace_encode(s, params.dna_block_len, 0)
    print("b%d=%d" % (i, len(em)), end=" ")
print(flush=True)
parity = rs_short_encode(bases_to_bytes(emit0), params.ecc_outer)[params.dna_block_len // 4:]
print("rs16_parity_hex:", parity.hex())
print("parity_bases:", bytes_to_bases(parity))
block0 = emit0 + bytes_to_bases(parity)
print("block0_len:", len(block0), "=", params.dna_block_len, "+", params.parity_dna_len)

dna = codec.encode_payload(frame, nonce=rec["nonce"], flags=0)
res = codec.decode_payload(dna)
print()
print("full_dna_len:", len(dna), "= 5 x", params.block_dna_len)
print("full_dna_prefix120:", dna[:120])
print("decode_frame_exact:", res.payload == frame, "payload_bytes:", res.payload_bytes,
      "n_blocks:", res.n_blocks, "recovered:", res.recovered_blocks, "preamble_ok:", res.preamble_ok)
print("decoded_latents_exact:", res.payload[23:23 + 64] == rec["latents"])

from dna_mvp.mvp5g_frame import unpack_p5g_frame
fr = unpack_p5g_frame(res.payload)
print("unpacked_latents_match:", fr.payload == rec["latents"], "image_id:", fr.image_id, "nonce:", fr.nonce)

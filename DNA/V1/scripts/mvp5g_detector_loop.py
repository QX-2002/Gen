"""MVP5-G 阶段 3：运行三种 detector-in-the-loop 更新策略。

每种策略会选择 detector 反馈强度（对排名策略还会重新拟合反馈方向）。
所有策略的最终证据都来自用真实离散 P5G codec 重新生成的序列，并由
独立的 detector seed 评分。软代理损失会被报告，但绝不作为最终数值。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from dna_mvp.baselines import BASES
from dna_mvp.detector import DetectorConfig, train_kmer_detector
from dna_mvp.detector4 import Detector4Config, evaluate_views
from dna_mvp.dna_lm import DNA_LM
from dna_mvp.metrics import gc_content
from dna_mvp.mvp5g_calibrator import P5GCalibratorConfig
from dna_mvp.mvp5g_codec import Codec5Error, P5GParams
from dna_mvp.mvp5g_detector_loop import (
    apply_direction,
    fit_feedback_direction,
    optimize_soft_surrogate,
    teacher_forced_logits,
)
from dna_mvp.mvp5g_pipeline import P5GRunner, gc_matched_negatives, load_reference_text


def split_by_image(rows, train_f=0.5, val_f=0.25):
    groups = sorted({int(r["image_id"]) for r in rows})
    n = len(groups)
    a = max(1, int(round(n * train_f)))
    b = max(a + 1, int(round(n * (train_f + val_f))))
    train_ids = set(groups[:a])
    val_ids = set(groups[a:b])
    test_ids = set(groups[b:]) or set(groups[-1:])
    out = {"train": [], "val": [], "test": []}
    for i, r in enumerate(rows):
        gid = int(r["image_id"])
        if gid in train_ids:
            out["train"].append(i)
        elif gid in val_ids:
            out["val"].append(i)
        else:
            out["test"].append(i)
    if not out["test"]:
        out["test"] = out["val"] or out["train"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generation-dir", default="artifacts/mvp5g/gen_marginal_raw")
    ap.add_argument("--lm-checkpoint", default="artifacts/checkpoints/dna_lm_full_ft/best.pt")
    ap.add_argument("--payloads", type=int, default=24)
    ap.add_argument("--alphas", default="-0.4,0.0,0.2,0.4,0.8")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-pad", type=int, default=24)
    ap.add_argument("--search-seed", type=int, default=7)
    ap.add_argument("--test-seed", type=int, default=2024)
    ap.add_argument("--views", default="full,body_128")
    ap.add_argument("--final-detectors", default="kmer,cnn")
    ap.add_argument("--cnn-epochs", type=int, default=8)
    ap.add_argument("--out-dir", default="artifacts/mvp5g/detector_loop")
    args = ap.parse_args()

    gen = Path(args.generation_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    params = P5GParams.from_dict(json.loads((gen / "params.json").read_text(encoding="utf-8")))
    bundle = P5GCalibratorConfig.load(gen / "calibrator.json")
    rows = []
    with (gen / "sequences.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    rows = rows[: args.payloads]
    frames = [bytes.fromhex(r["frame_hex"]) for r in rows]
    nonces = [int(r["nonce"]) for r in rows]
    flags = [int(r.get("flags", 0)) for r in rows]
    split = split_by_image(rows)
    print("payloads", len(rows), "split", {k: len(v) for k, v in split.items()}, flush=True)

    lm = DNA_LM.load_checkpoint(args.lm_checkpoint, map_location="cpu").to(args.device).eval()
    alphas = [float(x) for x in args.alphas.split(",") if x]

    # 反馈偏置会改变输出的长度，因此保留一个带余量的工作 block 长度，
    # 并在带偏置的编码可能溢出时增大它。
    state = {"L": int(math.ceil(params.dna_block_len * 1.6 / 4.0) * 4)}

    def generate(direction, alpha, idx):
        b = apply_direction(bundle, direction, alpha) if direction else bundle
        while True:
            p = replace(params, dna_block_len=state["L"])
            runner = P5GRunner(lm, p, calibration=b.calibration,
                               constraint=b.constraint, device=args.device,
                               batch_pad=args.batch_pad, batched=True, pad_mode="cycle")
            try:
                dnas = runner.encode([frames[i] for i in idx], [nonces[i] for i in idx],
                                     [flags[i] for i in idx])
            except Codec5Error:
                state["L"] = int(math.ceil(state["L"] * 1.25 / 4.0) * 4)
                if state["L"] > 12 * int(params.dna_block_len):
                    raise
                continue
            res = runner.decode(dnas)
            exact = sum(1 for r, i in zip(res, idx) if r.payload == frames[i])
            return dnas, exact

    # baseline 与匹配的真实负样本
    base_dnas, base_exact = generate(None, 0.0, list(range(len(rows))))
    gcs = [gc_content(d) for d in base_dnas]
    length = int(np.median([len(d) for d in base_dnas]))
    ref = load_reference_text("chr22")
    negs = gc_matched_negatives(ref, length=length, gcs=gcs, n=len(rows), seed=42)
    real_seqs = [n["seq"] for n in negs]
    neg_groups = [["chr22", n["start"]] for n in negs]

    def pos_rows(dnas, idx):
        return [{"seq": dnas[k], "label": 1, "group": [int(rows[i]["image_id"]), 42]}
                for k, i in enumerate(idx)]

    tr, va, te = split["train"], split["val"], split["test"]
    tr_gen = [base_dnas[i] for i in tr]
    tr_real = [real_seqs[i] for i in tr]

    # 内部搜索 detector：在 train+val 上对生成序列与真实序列做 k-mer
    def inner_val_auc(pos_seqs, pos_idx):
        pos = list(pos_seqs) + [base_dnas[i] for i in va]
        neg = [real_seqs[i] for i in pos_idx] + [real_seqs[i] for i in va]
        groups = ([(int(rows[i]["image_id"]), 42) for i in pos_idx]
                  + [(int(rows[i]["image_id"]), 42) for i in va]
                  + [("chr22", int(negs[i]["start"])) for i in pos_idx]
                  + [("chr22", int(negs[i]["start"])) for i in va])
        _model, rep = train_kmer_detector(pos, neg, groups=groups,
                                          config=DetectorConfig(seed=args.search_seed,
                                                                device="cpu"))
        v = rep.get("val") or rep.get("test") or {}
        return float(v.get("auc", float("nan")))

    def search(direction, label):
        history = []
        best_alpha, best_auc = 0.0, float("inf")
        for alpha in alphas:
            dnas, _exact = generate(direction, alpha, tr)
            auc = inner_val_auc([dnas[k] for k in range(len(tr))], tr)
            history.append({"alpha": alpha, "val_auc": auc})
            if auc == auc and auc < best_auc:
                best_auc, best_alpha = auc, alpha
        return best_alpha, best_auc, history

    results = {"baseline": {"alpha": 0.0, "direction": None}}

    # --- 方法 1：黑盒验证集校准 -----------------------
    direction0 = fit_feedback_direction(tr_gen, tr_real,
                                        kmer_order=int(bundle.calibration.kmer_order))
    a_bb, auc_bb, hist_bb = search(direction0, "blackbox")
    results["blackbox_validation"] = {"alpha": a_bb, "val_auc": auc_bb,
                                      "history": hist_bb, "direction": direction0}
    print("blackbox alpha", a_bb, "val_auc", auc_bb, flush=True)

    # --- 方法 2：基于排名的更新 -----------------------------------
    direction_r = direction0
    a_r = 0.0
    hist_r = []
    for r in range(int(args.rounds)):
        a_iter, auc_iter, h = search(direction_r, "rank")
        hist_r.append({"round": r, "alpha": a_iter, "val_auc": auc_iter, "history": h})
        dnas, _ = generate(direction_r, a_iter, tr)
        direction_r = fit_feedback_direction([dnas[k] for k in range(len(tr))], tr_real,
                                             kmer_order=int(bundle.calibration.kmer_order))
        a_r = a_iter
    results["ranking_policy_gradient"] = {"alpha": a_r, "history": hist_r,
                                          "direction": direction_r}
    print("ranking alpha", a_r, flush=True)

    # --- 方法 3：可微的软代理 --------------------------
    logits4, tokens, lengths = teacher_forced_logits(lm, tr_gen, device=args.device)
    # 按位置叠加已有的校准偏置（不含反馈）
    cal = bundle.calibration
    eff = logits4.astype(np.float64).copy()
    for n in range(len(tr_gen)):
        k = int(lengths[n])
        for i in range(k):
            ctx = tr_gen[n][max(0, i - cal.local_window):i]
            eff[n, i] += np.asarray(cal.adjust([0.0, 0.0, 0.0, 0.0], ctx))
    a_soft, hist_soft = optimize_soft_surrogate(
        eff.astype(np.float32), tokens, lengths, direction0, grid=alphas,
        kmer_order=int(cal.kmer_order), local_window=int(cal.local_window),
        n_buckets=int(cal.n_buckets))
    results["soft_sequence_surrogate"] = {"alpha": a_soft, "history": hist_soft,
                                          "direction": direction0}
    print("soft alpha", a_soft, "history", hist_soft, flush=True)

    # --- 在测试 payload 上的最终独立评估 --------------------
    final = {}
    for name in ("baseline", "blackbox_validation", "ranking_policy_gradient",
                 "soft_sequence_surrogate"):
        info = results[name]
        dnas, exact = generate(info.get("direction"), float(info["alpha"]),
                               list(range(len(rows))))
        pos = [{"seq": dnas[k], "label": 1, "group": [int(rows[k]["image_id"]), 42]}
               for k in range(len(rows))]
        neg_rows = [{"seq": real_seqs[i], "label": 0, "group": neg_groups[i]}
                    for i in range(len(rows))]
        cfg = Detector4Config(seed=args.test_seed, device=args.device,
                              cnn_epochs=args.cnn_epochs)
        rep = evaluate_views(pos + neg_rows, views=[v for v in args.views.split(",") if v],
                             detectors=[d for d in args.final_detectors.split(",") if d],
                             config=cfg, seed=args.test_seed, max_len=1024)
        entry = {"alpha": info["alpha"], "decode_exact": exact, "views": {}}
        for view, dets in rep.items():
            entry["views"][view] = {}
            meta = dets.get("_meta", {})
            for det, r in dets.items():
                if det == "_meta":
                    continue
                test = r.get("test", {}) or {}
                entry["views"][view][det] = {
                    "test_auc": test.get("auc"), "auc_ci95": test.get("auc_ci95"),
                    "length_only_auc": meta.get("length_only_auc")}
        final[name] = entry
        print("final", name, "exact", exact,
              {v: {d: (round(x["test_auc"], 4) if x["test_auc"] else None)
                   for d, x in ds.items()} for v, ds in entry["views"].items()}, flush=True)

    out = {"seconds": time.time() - t0, "generation_dir": str(gen),
           "payloads": len(rows), "split": {k: len(v) for k, v in split.items()},
           "alphas": alphas, "updates": results, "final_test": final}
    (out_dir / "detector_loop.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = ["# MVP5-G detector-in-the-loop", "",
             "generation=%s payloads=%d test_seed=%d" % (gen, len(rows), args.test_seed), "",
             "| method | alpha | view | detector | test AUC | 95% CI |", "|---|---|---|---|---|---|"]
    for name, entry in final.items():
        for view, dets in entry["views"].items():
            for det, x in dets.items():
                ci = x.get("auc_ci95")
                lines.append("| %s | %.2f | %s | %s | %s | %s |" % (
                    name, entry["alpha"], view, det,
                    ("%.4f" % x["test_auc"]) if x["test_auc"] is not None else "-",
                    ("[%.4f, %.4f]" % (ci[0], ci[1])) if ci else "-"))
    (out_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("detector loop done in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()

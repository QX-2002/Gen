"""MVP5-G detector：在多个 view 上对真实与生成序列进行独立分类。

使用 MVP4 detector 套件（k-mer/MLP、字符 CNN、字符 Transformer），
采用分组划分与 bootstrap CI。标准 view 来自
dna_mvp.detector4.build_views；逐 block 区域（block_start、block_end、
data、ecc）跨 block 拼接，以免单个 block 的泄漏被稀释。
每个 view 都会报告仅基于长度的 AUC。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from dna_mvp.detector4 import Detector4Config, evaluate_views, load_rows

STANDARD_VIEWS = ("full", "prefix_8", "prefix_32", "body_8", "body_32", "body_64",
                  "body_128")
CUSTOM_VIEWS = ("block_start", "block_end", "data", "ecc")


def _concat(seq: str, block_len: int, parity_len: int, lo: int, hi: int) -> str:
    B = block_len + parity_len
    k = len(seq) // B if B else 0
    if k <= 0:
        return seq[:hi - lo]
    return "".join(seq[i * B + lo:i * B + hi] for i in range(k))


def custom_builder(name: str, block_len: int, parity_len: int):
    B = block_len + parity_len
    if name == "block_start":
        w = min(16, block_len)

        def fn(seq: str) -> str:
            k = len(seq) // B if B else 0
            return "".join(seq[i * B:i * B + w] for i in range(k)) if k else seq[:w]
        return fn
    if name == "block_end":
        w = min(16, block_len)

        def fn(seq: str) -> str:
            k = len(seq) // B if B else 0
            return "".join(seq[i * B + B - w:i * B + B] for i in range(k)) if k else seq[-w:]
        return fn
    if name == "data":
        return lambda seq: _concat(seq, block_len, parity_len, 0, block_len)
    if name == "ecc":
        return lambda seq: _concat(seq, block_len, parity_len, block_len, B)
    raise ValueError("unknown custom view: " + name)


def synth_rows(rows, fn):
    return [{"seq": fn(r["seq"]), "label": int(r["label"]), "group": r["group"]}
            for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="artifacts/mvp5g/generation/dataset.jsonl")
    ap.add_argument("--params", default="artifacts/mvp5g/generation/params.json")
    ap.add_argument("--views", default="full,prefix_8,prefix_32,body_8,body_32,body_64,body_128,block_start,block_end,data,ecc")
    ap.add_argument("--detectors", default="kmer,mlp,cnn,transformer")
    ap.add_argument("--transformer-views", default="full,body_128,data,ecc")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cnn-epochs", type=int, default=12)
    ap.add_argument("--cnn-length", type=int, default=512)
    ap.add_argument("--transformer-epochs", type=int, default=15)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--out-dir", default="artifacts/mvp5g/detectors")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    params = json.loads(Path(args.params).read_text(encoding="utf-8"))
    block_len = int(params["dna_block_len"])
    parity_len = int(params["parity_dna_len"])
    rows = load_rows(args.dataset)
    labels = [r["label"] for r in rows]
    print("dataset rows", len(rows), "pos", sum(labels), "neg", len(labels) - sum(labels),
          "block_len", block_len, "parity_len", parity_len, flush=True)

    all_views = [v for v in args.views.split(",") if v]
    detectors = [d for d in args.detectors.split(",") if d]
    transformer_views = set(v for v in args.transformer_views.split(",") if v)
    non_transformer = [d for d in detectors if d != "transformer"]
    cfg = Detector4Config(seed=args.seed, device=args.device, cnn_epochs=args.cnn_epochs,
                          cnn_length=args.cnn_length,
                          transformer_epochs=args.transformer_epochs)

    base_views = [v for v in all_views if v in STANDARD_VIEWS]
    custom = [v for v in all_views if v in CUSTOM_VIEWS]
    result = {}

    def merge(source, view, keep_meta=True):
        entry = dict(source[view])
        for det, rep in entry.items():
            if det == "_meta":
                continue
            test = rep.get("test", {}) or {}
            rep["test_auc"] = test.get("auc")
            rep["auc_ci95"] = test.get("auc_ci95")
            rep["f1"] = test.get("f1")
            rep["accuracy"] = test.get("accuracy")
        result[view] = entry

    if base_views and non_transformer:
        rep = evaluate_views(rows, views=base_views, detectors=non_transformer, config=cfg,
                             max_len=args.max_len, seed=args.seed)
        for v in base_views:
            merge(rep, v)
    if "transformer" in detectors:
        tv = [v for v in base_views if v in transformer_views]
        if tv:
            rep = evaluate_views(rows, views=tv, detectors=["transformer"], config=cfg,
                                 max_len=args.max_len, seed=args.seed)
            for v in tv:
                result.setdefault(v, {})
                result[v].update(rep[v])

    for v in custom:
        srows = synth_rows(rows, custom_builder(v, block_len, parity_len))
        dets = list(non_transformer)
        if "transformer" in detectors and v in transformer_views:
            dets = dets + ["transformer"]
        if not dets:
            continue
        rep = evaluate_views(srows, views=["full"], detectors=dets, config=cfg,
                             max_len=0, seed=args.seed)
        entry = dict(rep["full"])
        for det, r in entry.items():
            if det == "_meta":
                continue
            test = r.get("test", {}) or {}
            r["test_auc"] = test.get("auc")
            r["auc_ci95"] = test.get("auc_ci95")
            r["f1"] = test.get("f1")
            r["accuracy"] = test.get("accuracy")
        result[v] = entry

    summary = {"seconds": time.time() - t0, "dataset": args.dataset,
               "block_len": block_len, "parity_len": parity_len,
               "n_pos": int(sum(labels)), "n_neg": int(len(labels) - sum(labels)),
               "views": all_views, "detectors": detectors,
               "results": result}
    (out_dir / "detector_summary.json").write_text(json.dumps(summary, indent=2),
                                                   encoding="utf-8")

    lines = ["# MVP5-G detector (grouped split, bootstrap 95% CI)", "",
             "dataset=%s pos=%d neg=%d block_len=%d parity_len=%d" % (
                 args.dataset, summary["n_pos"], summary["n_neg"], block_len, parity_len),
             "", "| view | detector | AUC | 95% CI | F1 | acc | len-only | n_test |",
             "|---|---|---|---|---|---|---|---|"]
    for v in all_views:
        entry = result.get(v)
        if not entry:
            continue
        meta = entry.get("_meta", {})
        la = meta.get("length_only_auc")
        for det in detectors:
            rep = entry.get(det)
            if not rep:
                continue
            auc = rep.get("test_auc")
            ci = rep.get("auc_ci95")
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                v, det,
                ("%.4f" % auc) if auc is not None else "-",
                ("[%.4f, %.4f]" % (ci[0], ci[1])) if ci else "-",
                ("%.4f" % rep["f1"]) if rep.get("f1") is not None else "-",
                ("%.4f" % rep["accuracy"]) if rep.get("accuracy") is not None else "-",
                ("%.4f" % la) if la is not None else "-",
                rep.get("n_test", "-")))
    (out_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("detector done in", round(time.time() - t0, 1), "s")
    print("wrote", out_dir)


if __name__ == "__main__":
    main()

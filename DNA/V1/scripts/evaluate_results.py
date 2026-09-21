#!/usr/bin/env python
"""汇总实验指标：可逆性、效率、约束、风格。

用法:
    conda run -n Genesis2.5.1 python scripts/evaluate_results.py \
        --run-dir artifacts/experiments/<run_id> \
        [--codec-config configs/codec_v1.yaml] \
        [--out artifacts/experiments/<run_id>/metrics.json] \
        [--no-style] [--skip-decode]

对每张已编码图像，本脚本会重新解码 DNA（不使用模型），比较 byte-exact
恢复情况，计算约束/风格指标，并写出指标表和 JSON 报告。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dna_image.codebook import load_codebook  # noqa: E402
from dna_image.config import load_codec_config, load_yaml  # noqa: E402
from dna_image.decoder import decode_dna  # noqa: E402
from dna_image.encoder import dna_checksum  # noqa: E402
from dna_image.metrics import (  # noqa: E402
    dna_constraint_metrics,
    markov_nll,
    merge_style_reference,
    style_metrics,
)


def _read_fasta(path: Path) -> str:
    lines = []
    with open(path, "r", encoding="ascii") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(">"):
                continue
            lines.append(line)
    return "".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Evaluate an encoding experiment")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--codec-config", default="configs/codec_v1.yaml")
    p.add_argument("--out", default=None)
    p.add_argument("--no-style", action="store_true")
    p.add_argument("--skip-decode", action="store_true")
    args = p.parse_args(argv)

    run_dir = Path(args.run_dir)
    codec_cfg = load_codec_config(args.codec_config)
    codebook = load_codebook(codec_cfg["codec"]["codebook_path"])

    # 收集 (split, image_id, method, beam) -> 文件（元数据来自 sidecar）
    encoded_root = Path(codec_cfg["output"]["encoded_root"])
    records = []
    fasta_files = sorted((encoded_root / run_dir.name).glob("*.fasta"))
    if not fasta_files:
        # 也许 run-dir 本身包含 fasta 文件
        fasta_files = sorted(run_dir.glob("*.fasta"))
    for fp in fasta_files:
        jp = fp.with_suffix(".json")
        sidecar = {}
        if jp.is_file():
            sidecar = json.loads(jp.read_text(encoding="utf-8"))
        split = sidecar.get("split", "test")
        image_id = sidecar.get("image_id")
        if image_id is None:
            # 回退：从 "<split>_<image_id>_..." 解析末尾整数
            stem = fp.stem
            parts = stem.split("_")
            for i in range(len(parts) - 1, -1, -1):
                if parts[i].isdigit():
                    image_id = int(parts[i])
                    break
        records.append(
            {
                "split": split,
                "image_id": int(image_id),
                "method": sidecar.get("method", "?"),
                "beam_size": (sidecar.get("search") or {}).get("score_breakdown", {}).get("beam_size"),
                "fasta": fp,
                "sidecar": sidecar,
            }
        )

    if not records:
        print(f"未找到编码产物: {run_dir}", file=sys.stderr)
        return 1

    # 风格参考（T2T held-out 区域）
    reference = None
    ref_region = None
    ref_path = Path(codec_cfg["t2t_style_reference"]["out"])
    if not args.no_style and ref_path.is_file():
        reference = json.loads(ref_path.read_text(encoding="utf-8"))
        try:
            from dna_lm.fasta import load_fasta_index, read_region

            tref = codec_cfg["t2t_style_reference"]
            idx = load_fasta_index(tref["fasta"])
            ref_region = read_region(
                tref["fasta"], tref["contig"], tref["start"],
                tref["start"] + tref["length"], index=idx,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 无法读取 T2T 参考区域: {exc}", file=sys.stderr)

    metrics_rows = []
    for rec in sorted(records, key=lambda r: (r["image_id"], r["method"], r["beam_size"] or 0)):
        dna = _read_fasta(rec["fasta"])
        row = {
            "split": rec["split"],
            "image_id": rec["image_id"],
            "method": rec["method"],
            "beam_size": rec["beam_size"],
            "dna_length": len(dna),
            "dna_checksum": dna_checksum(dna),
            "encoded_bits_per_nt": rec["sidecar"].get("bits_per_nt"),
            "encode_elapsed_s": rec["sidecar"].get("elapsed_s"),
            "context_window": rec["sidecar"].get("context_window"),
            "lm_sum_logprob": (rec["sidecar"].get("search") or {}).get("score_breakdown", {}).get("lm_sum_logprob"),
            "total_score": (rec["sidecar"].get("search") or {}).get("score_breakdown", {}).get("total_score"),
            "decode_elapsed_s": None,
            "byte_exact": None,
            "crc_ok": None,
            "payload_bytes": None,
            "image_id_recovered": None,
        }
        if not args.skip_decode:
            t0 = time.time()
            decode_method = "fixed_2bit" if rec["method"] == "fixed_2bit" else "codebook4"
            try:
                decoded = decode_dna(dna, codebook, method=decode_method)
                row["decode_elapsed_s"] = round(time.time() - t0, 4)
                row["crc_ok"] = decoded.crc_ok
                row["payload_bytes"] = len(decoded.payload)
                row["image_id_recovered"] = decoded.frame.image_id
                row["width"] = decoded.frame.width
                row["height"] = decoded.frame.height
                # 与原始灰度 payload 比较 byte-exact（解码器本身从不读取
                # CIFAR 数据；本评估器会读取）。
                from dna_image.cifar import load_image_gray
                from dna_image.grayscale import gray_to_bytes

                original = gray_to_bytes(load_image_gray(rec["split"], rec["image_id"]))
                row["byte_exact"] = decoded.payload == original
                row["decode_ok"] = True
            except Exception as exc:  # noqa: BLE001
                row["decode_ok"] = False
                row["decode_error"] = str(exc)
        row.update(dna_constraint_metrics(dna))
        if ref_region is not None:
            row["markov3_nll_ref_fitted"] = round(
                markov_nll(dna, order=3, reference=ref_region), 6
            )
        if reference is not None:
            sm = style_metrics(dna, reference)
            for k in ("jsd_k1", "jsd_k2", "jsd_k3", "jsd_k4", "jsd_k6", "cpg_oe"):
                if k in sm:
                    row[k] = round(sm[k], 6) if isinstance(sm[k], float) else sm[k]
        metrics_rows.append(row)

    out_path = Path(args.out) if args.out else run_dir / "metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "run_dir": str(run_dir),
        "n_images": len(metrics_rows),
        "rows": metrics_rows,
        "reference": reference.get("length") if reference else None,
        "summary": _summarize(metrics_rows),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"metrics: {out_path}")

    # 人类可读表格
    hdr = f"{'img':>5} {'method':<14} {'beam':>4} {'len':>7} {'bits/nt':>8} {'byte_exact':>10} {'crc':>4} {'GC':>6} {'maxHP':>5} {'JSD2':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in metrics_rows:
        print(
            f"{r['image_id']:>5} {r['method']:<14} {str(r['beam_size']):>4} "
            f"{r['dna_length']:>7} {str(r.get('encoded_bits_per_nt')):>8} "
            f"{str(r.get('byte_exact')):>10} {str(r.get('crc_ok')):>4} "
            f"{r['gc_global']:>6.3f} {r['max_homopolymer']:>5} "
            f"{str(round(r.get('jsd_k2', float('nan')), 4)):>8}"
        )
    if report["summary"]:
        print("\n== 按方法汇总（均值） ==")
        s_hdr = f"{'method':<14} {'beam':>4} {'n':>3} {'byte_exact':>10} {'crc':>4} {'len':>7} {'GC':>6} {'maxHP':>5} {'lm_sum':>10} {'t(s)':>8}"
        print(s_hdr)
        print("-" * len(s_hdr))
        for s in report["summary"]:
            print(
                f"{s['method']:<14} {str(s['beam_size']):>4} {s['n']:>3} "
                f"{s['byte_exact_rate']:>10.3f} {s['crc_rate']:>4.3f} "
                f"{s['dna_length']:>7.0f} {s['gc_global']:>6.3f} {s['max_homopolymer']:>5.1f} "
                f"{s.get('lm_sum_logprob', 0):>10.1f} {s['elapsed_s']:>8.2f}"
            )
    return 0


def _summarize(rows):
    """按 (method, beam_size) 聚合指标。"""
    groups = {}
    for r in rows:
        key = (r["method"], r.get("beam_size"))
        groups.setdefault(key, []).append(r)
    out = []
    for (method, beam), rs in sorted(groups.items()):
        ok = [r for r in rs if r.get("byte_exact") is True]
        crc = [r for r in rs if r.get("crc_ok") is True]
        out.append(
            {
                "method": method,
                "beam_size": beam,
                "n": len(rs),
                "byte_exact_rate": len(ok) / len(rs),
                "crc_rate": len(crc) / len(rs),
                "dna_length": sum(r["dna_length"] for r in rs) / len(rs),
                "gc_global": sum(r["gc_global"] for r in rs) / len(rs),
                "max_homopolymer": max(r["max_homopolymer"] for r in rs),
                "lm_sum_logprob": (
                    sum(r.get("lm_sum_logprob") or 0 for r in rs) / len(rs)
                ),
                "elapsed_s": sum(r.get("encode_elapsed_s") or 0 for r in rs) / len(rs),
            }
        )
    return out


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

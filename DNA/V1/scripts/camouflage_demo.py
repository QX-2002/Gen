#!/usr/bin/env python
"""参考模板（camouflage）模式：端到端 PoC + minimap2 比对。

用法:
    conda run -n Genesis2.5.1 python scripts/camouflage_demo.py \
        --split test --image-id 0 \
        --template-contig chr1 --template-start 2174951 --template-length 41840 \
        --codebook artifacts/codebooks/codebook_v1.json \
        --mmi dataset/T2Ths1/hs1.mmi

流程: image -> gray -> frame(v1) -> 在参考窗口副本上的自由位置 payload ->
DNA（与该 locus 约 92% 恒等率）-> minimap2 -> 解码 -> byte-exact + CRC。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dna_image.camouflage import (  # noqa: E402
    CamouflageConfig,
    decode_camouflage,
    encode_camouflage,
    measure_identity,
)
from dna_image.cifar import load_image_gray  # noqa: E402
from dna_image.frame import unpack_frame  # noqa: E402
from dna_image.grayscale import gray_to_bytes  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Camouflage-mode PoC + minimap2")
    p.add_argument("--split", default="test")
    p.add_argument("--image-id", type=int, default=0)
    p.add_argument("--template-contig", default="chr1")
    p.add_argument("--template-start", type=int, default=2174951)
    p.add_argument("--template-length", type=int, default=41840)
    p.add_argument("--n-free", type=int, default=4184)
    p.add_argument("--fasta", default="dataset/T2Ths1/hs1.fa")
    p.add_argument("--mmi", default="dataset/T2Ths1/hs1.mmi")
    p.add_argument("--out-dir", default="artifacts/camouflage")
    p.add_argument("--skip-minimap2", action="store_true")
    args = p.parse_args(argv)

    cfg = CamouflageConfig(length=args.template_length, n_free=args.n_free)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 模板窗口（所选 locus 构造上无 N）
    from dna_lm.fasta import load_fasta_index, read_region

    t0 = time.time()
    idx = load_fasta_index(args.fasta)
    template = read_region(
        args.fasta, args.template_contig, args.template_start,
        args.template_start + args.template_length, index=idx,
    )
    assert all(c in "ACGT" for c in template), "模板必须无 N（请换窗口）"
    print(f"模板: {args.template_contig}:{args.template_start}-"
          f"{args.template_start + args.template_length} ({len(template)} nt, "
          f"GC={template.count('C') + template.count('G')}/{len(template):.3f})")

    # 2) frame payload
    gray = load_image_gray(args.split, args.image_id)
    payload = gray_to_bytes(gray)
    from dna_image.frame import pack_frame

    frame = pack_frame(payload, args.image_id)
    print(f"frame: {len(frame)} bytes (payload {len(payload)}, image {args.image_id})")

    # 3) 编码
    t1 = time.time()
    dna = encode_camouflage(frame, template, cfg)
    t_encode = time.time() - t1
    ident = measure_identity(dna, template)
    print(f"编码: {len(dna)} nt in {t_encode:.2f}s | 与模板恒等率 {ident:.4f} "
          f"(期望 {cfg.expected_identity:.4f}, 最坏 {cfg.worst_case_identity:.4f})")
    assert ident >= cfg.worst_case_identity - 1e-9

    # 4) 写入 FASTA（80 列）
    name = f"camouflage_{args.split}_{args.image_id}"
    fasta_path = out_dir / f"{name}.fasta"
    with open(fasta_path, "w") as f:
        f.write(f">{name} contig={args.template_contig} start={args.template_start}\n")
        for i in range(0, len(dna), 80):
            f.write(dna[i : i + 80] + "\n")
    print(f"FASTA: {fasta_path}")

    # 5) 解码（无需模板）
    t2 = time.time()
    recovered = decode_camouflage(dna, cfg)
    f = unpack_frame(recovered)  # 此处校验 CRC
    t_decode = time.time() - t2
    ok = f.payload == payload and f.image_id == args.image_id
    print(f"解码: {t_decode:.3f}s | byte-exact={ok} CRC=OK(unpack通过) image_id={f.image_id}")
    if not ok:
        print("解码失败!", file=sys.stderr)
        return 1

    # 6) minimap2 比对（可选）
    mm_result = None
    if not args.skip_minimap2 and Path(args.mmi).is_file():
        mmi = args.mmi
        for preset in ("asm20", "map-ont"):
            paf = out_dir / f"{name}_{preset}.paf"
            cmd = [
                "minimap2", "-x", preset, "-t", "8", mmi, str(fasta_path),
            ]
            with open(paf, "w") as pf:
                subprocess.run(cmd, stdout=pf, stderr=subprocess.DEVNULL, check=False)
            best = _best_aln(paf)
            mm_result = mm_result or {}
            mm_result[preset] = best
            print(
                f"minimap2 {preset:8s}: {best['n']} alignments | best: "
                f"{best['target']} ident={best['identity']:.3f} cov={best['coverage']:.3f} "
                f"mapq={best['mapq']}"
            )
    else:
        print("跳过 minimap2（--skip-minimap2 或无索引）")

    report = {
        "split": args.split, "image_id": args.image_id,
        "template": f"{args.template_contig}:{args.template_start}",
        "dna_length": len(dna), "identity_vs_template": ident,
        "expected_identity": cfg.expected_identity,
        "byte_exact": bool(ok), "crc_ok": True,
        "encode_s": round(t_encode, 3), "decode_s": round(t_decode, 3),
        "minimap2": mm_result,
        "config": {"length": cfg.length, "n_free": cfg.n_free,
                   "free_seed": cfg.free_seed, "white_seed": cfg.white_seed},
    }
    (out_dir / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"报告: {out_dir}/{name}.json")
    return 0


def _best_aln(paf_path: Path) -> dict:
    rows = []
    if not paf_path.is_file():
        return {"n": 0, "target": "-", "identity": 0.0, "coverage": 0.0, "mapq": 0}
    for line in paf_path.read_text().splitlines():
        p = line.split("\t")
        if len(p) < 12:
            continue
        qlen, qs, qe, t = int(p[1]), int(p[2]), int(p[3]), p[5]
        ts, te, n_m, aln = int(p[7]), int(p[8]), int(p[9]), int(p[10])
        mapq = int(p[11])
        rows.append({
            "target": f"{t}:{ts}-{te}", "identity": n_m / aln if aln else 0.0,
            "coverage": (qe - qs) / qlen if qlen else 0.0, "mapq": mapq,
        })
    if not rows:
        return {"n": 0, "target": "-", "identity": 0.0, "coverage": 0.0, "mapq": 0}
    best = max(rows, key=lambda r: r["coverage"] * r["identity"])
    return {"n": len(rows), **best}


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

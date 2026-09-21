#!/usr/bin/env python
"""构建 T2T held-out 风格参考（k-mer 频率、CpG o/e）。

使用只读的 ``dataset/T2Ths1/hs1.fa`` 中 **chr22** 的固定窗口
（模型的测试染色体，训练中从未见过），并写入
``artifacts/t2t_ref/chr22_ref_stats.json``。

用法:
    conda run -n Genesis2.5.1 python scripts/build_t2t_reference.py \
        [--config configs/codec_v1.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dna_image.config import load_codec_config  # noqa: E402
from dna_image.metrics import merge_style_reference  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build T2T held-out style reference")
    p.add_argument("--config", default="configs/codec_v1.yaml")
    p.add_argument("--out", default=None)
    p.add_argument("--contig", default=None)
    p.add_argument("--start", type=int, default=None)
    p.add_argument("--length", type=int, default=None)
    args = p.parse_args(argv)

    cfg = load_codec_config(args.config)
    ref = cfg["t2t_style_reference"]
    fasta = ref["fasta"]
    contig = args.contig or ref["contig"]
    start = args.start if args.start is not None else int(ref["start"])
    length = args.length if args.length is not None else int(ref["length"])
    out = args.out or ref["out"]
    k_values = list(ref.get("k_values", [1, 2, 3, 4, 6]))

    from dna_lm.fasta import read_region

    t0 = time.time()
    print(f"读取 {contig}:{start}-{start+length} ...", file=sys.stderr)
    region = read_region(fasta, contig, start, start + length)
    region = "".join(ch for ch in region if ch in "ACGT")
    print(f"region 长度: {len(region)} (过滤 N/其它后)", file=sys.stderr)
    stats = merge_style_reference(region, k_values=k_values)
    stats["contig"] = contig
    stats["start"] = start
    stats["length_requested"] = length
    stats["gc"] = round(stats["gc"], 6)
    stats["cpg_oe"] = round(stats["cpg_oe"], 6)
    stats["elapsed_s"] = round(time.time() - t0, 2)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False)
        f.write("\n")
    print(f"参考统计已写入: {out}")
    print(f"GC={stats['gc']}  CpG o/e={stats['cpg_oe']}  length={stats['length']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

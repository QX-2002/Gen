#!/usr/bin/env python
"""构建并冻结 codebook（确定性、校验和验证）。

用法:
    conda run -n Genesis2.5.1 python scripts/build_codebook.py \
        --config configs/codec_v1.yaml [--out artifacts/codebooks/codebook_v1.json]
"""

from __future__ import annotations

import argparse
import json
import sys

from dna_image.codebook import build_codebook, save_codebook, verify_checksum
from dna_image.config import load_codec_config


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build the frozen DNA codebook")
    p.add_argument("--config", default="configs/codec_v1.yaml")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    cfg = load_codec_config(args.config)
    codec = cfg.get("codec", {})
    out = args.out or codec.get("codebook_path", "artifacts/codebooks/codebook_v1.json")
    seed = int(codec.get("build_seed", 20260830))
    k = int(codec.get("candidates_per_nibble", 8))

    body = build_codebook(
        seed=seed,
        candidates_per_nibble=k,
        max_homopolymer=int(codec.get("max_intra_codeword_homopolymer", 3)),
        gc_min=int(codec.get("gc_min_per_codeword", 1)),
        gc_max=int(codec.get("gc_max_per_codeword", 3)),
    )
    assert verify_checksum(body), "内部校验失败"
    save_codebook(body, out)
    print(f"codebook 已写入: {out}")
    print(f"codec_id: {body['codec_id']}")
    print(f"checksum: {body['checksum']}")
    stats = body["balance_stats"]
    print("== 平衡统计 ==")
    print("GC 分布 (per nibble):", stats["gc_distribution"])
    print("GC 均值范围:", stats["gc_mean_min"], "-", stats["gc_mean_max"])
    print("首碱基总计:", stats["first_base_total"])
    print("尾碱基总计:", stats["last_base_total"])
    print("最大 codeword 内 homopolymer:", stats["max_intra_homopolymer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

#!/usr/bin/env python
"""运行可选的 substitution-noise + Reed-Solomon 实验。

用法:
    conda run -n Genesis2.5.1 python scripts/run_noise_experiment.py \
        --split test --image-id 0 --method rule_greedy \
        --rates 0 0.001 0.005 0.01 0.02 --seeds 1 2 3 --parity 32 \
        --out artifacts/experiments/noise_smoke.json

按每个 rate 报告有无 ECC 时的 recovery / CRC / BER。不涵盖 insertion 和
deletion 错误（会破坏对齐；报告为不支持）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dna_image.codebook import load_codebook  # noqa: E402
from dna_image.config import (  # noqa: E402
    constraints_from_codec,
    load_codec_config,
    search_config_from_codec,
)
from dna_image.encoder import encode_image  # noqa: E402
from dna_image.noise import run_noise_experiment  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Substitution-noise + RS experiment")
    p.add_argument("--split", default="test")
    p.add_argument("--image-id", type=int, default=0)
    p.add_argument("--method", default="rule_greedy")
    p.add_argument("--rates", nargs="*", type=float, default=[0, 0.001, 0.005, 0.01, 0.02])
    p.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    p.add_argument("--parity", type=int, default=32)
    p.add_argument("--codec-config", default="configs/codec_v1.yaml")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    codec_cfg = load_codec_config(args.codec_config)
    codebook = load_codebook(codec_cfg["codec"]["codebook_path"])
    search_cfg = search_config_from_codec(codec_cfg, method=args.method, seed=42)
    cons = constraints_from_codec(codec_cfg)

    res = encode_image(
        args.split, args.image_id, args.method, codebook=codebook,
        search_cfg=search_cfg, constraints=cons,
    )
    result = run_noise_experiment(
        res.frame_bytes, res.gray_bytes, res.dna, codebook, args.rates, args.seeds, args.parity
    )
    out = args.out or f"artifacts/experiments/noise_{args.method}_img{args.image_id}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    # 汇总表
    by_rate = {}
    for r in result["rows"]:
        by_rate.setdefault(r["rate"], []).append(r)
    print(f"{'rate':>7} {'recov_no_ecc':>13} {'recov_ecc':>10} {'crc_no_ecc':>10} {'crc_ecc':>7} {'ber':>8}")
    for rate in sorted(by_rate):
        rows = by_rate[rate]
        rec_n = sum(r["recovered_no_ecc"] for r in rows) / len(rows)
        rec_e = sum(r["recovered_ecc"] for r in rows) / len(rows)
        crc_n = sum(r["crc_no_ecc"] for r in rows) / len(rows)
        crc_e = sum(r["crc_ecc"] for r in rows) / len(rows)
        ber = sum(r["ber_raw"] for r in rows) / len(rows)
        print(
            f"{rate:>7.3f} {rec_n:>13.2f} {rec_e:>10.2f} {crc_n:>10.2f} "
            f"{crc_e:>7.2f} {ber:>8.5f}"
        )
    print(f"结果: {out}")
    print("说明: 仅 substitution；indel 会破坏 4-nt 帧对齐，本实验明确不支持。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

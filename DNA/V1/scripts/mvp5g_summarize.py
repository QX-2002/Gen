"""MVP5-G 汇总器：把所有结果收集到一张机器可读且人类可读的表中。

为每个生成数据集计算自然度面板（GC、local-GC、CpG、
1-8mer JSD、homopolymer）、图像保真度（仅 VQ-VAE 与 DNA codec 误差），
并合并 artifacts/mvp5g 下的每个 summary.json / detector_summary.json /
noise summary / detector loop 结果。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from dna_mvp.cifar import load_image_gray
from dna_mvp.metrics import naturalness_report2, psnr, ssim, window_gc
from dna_mvp.mvp5g_pipeline import load_reference_text
from dna_mvp.vqvae import VQVAE


def load_summary(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def decode_image(vq, latents: bytes, grid: int) -> np.ndarray:
    idx = torch.tensor(list(latents), dtype=torch.long).reshape(grid, grid)
    out = vq.decode(idx)
    if out.ndim == 4:
        out = out[0, 0]
    elif out.ndim == 3:
        out = out[0]
    return np.clip(np.rint(out.detach().cpu().numpy() * 255.0), 0, 255).astype(np.uint8)


def trim_cycle_pad(block: str) -> str:
    """恢复 cycle 填充的定长 block 的真实输出前缀。

    cycle padding 会附加已输出碱基的一个前缀，因此 block 结尾是其自身
    开头的一份拷贝。找到使后缀等于同长度前缀的最小切分点；
    随机 DNA 基本不会较早满足该条件。
    """
    L = len(block)
    for m in range(1, L):
        if block[m:] == block[:L - m]:
            return block[:m]
    return block


def _data_text(rows, params: dict) -> str:
    L = int(params["dna_block_len"])
    B = int(params["block_dna_len_total"])
    parts = []
    for r in rows:
        dna = r["dna"]
        if B <= 0 or L <= 0:
            parts.append(dna)
            continue
        for i in range(len(dna) // B):
            parts.append(trim_cycle_pad(dna[i * B:i * B + L]))
    return "".join(parts)


def naturalness_for_dataset(gen_dir: Path, ref: str, max_seqs: int = 400) -> dict:
    rows = []
    seq_file = gen_dir / "sequences.jsonl"
    if not seq_file.is_file():
        return {}
    with seq_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    rows = rows[:max_seqs]
    if not rows:
        return {}
    params_file = gen_dir / "params.json"
    params = json.loads(params_file.read_text(encoding="utf-8")) if params_file.is_file() else {}
    generated = _data_text(rows, params)
    reference = ref[: max(len(generated), 200000)]
    rep = naturalness_report2(generated, reference, k_values=(1, 2, 3, 4, 6, 8),
                              local_windows=(100, 500, 1000), cpg_window=500,
                              max_homopolymer=48)
    rep["n_sequences"] = len(rows)
    rep["region"] = "trimmed_data_region"
    for w in (100, 500, 1000):
        rep["local_gc_std_%d" % w] = float(
            np.std(window_gc(generated, w, stride=max(1, w // 2))))
    return rep


def image_metrics(gen_dir: Path, decode_dir: Path, vq: VQVAE) -> dict:
    """对照原始图像，比较仅 VQ-VAE 的保真度与经 DNA codec 的保真度。"""
    if not (gen_dir / "sequences.jsonl").is_file():
        return {}
    if not (decode_dir / "recovered_latents.npz").is_file():
        return {}
    rows = []
    with (gen_dir / "sequences.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    npz = decode_dir / "recovered_latents.npz"
    if not npz.is_file():
        return {}
    data = np.load(npz)
    vq_only = []
    dna_only = []
    for i, row in enumerate(rows):
        key = "row_%d" % i
        if key not in data or "latent_hex" not in row:
            continue
        image_id = int(row["image_id"])
        original = load_image_gray("test", image_id)
        original_latents = bytes.fromhex(row["latent_hex"])
        vq_recon = decode_image(vq, original_latents, 8)
        dna_recon = decode_image(vq, data[key].tobytes(), 8)
        vq_only.append((psnr(original, vq_recon), ssim(original, vq_recon)))
        dna_only.append((psnr(original, dna_recon), ssim(original, dna_recon)))
    if not vq_only:
        return {}
    return {
        "n_images": len(vq_only),
        "vq_only_psnr_mean": float(np.mean([x[0] for x in vq_only])),
        "vq_only_ssim_mean": float(np.mean([x[1] for x in vq_only])),
        "dna_psnr_mean": float(np.mean([x[0] for x in dna_only])),
        "dna_ssim_mean": float(np.mean([x[1] for x in dna_only])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="artifacts/mvp5g")
    ap.add_argument("--vq-checkpoint", default="artifacts/checkpoints/vqvae_mvp_full/best.pt")
    ap.add_argument("--reference-contig", default="chr22")
    ap.add_argument("--max-seqs", type=int, default=400)
    ap.add_argument("--out", default="artifacts/mvp5g/collected_summary.json")
    ap.add_argument("--table", default="artifacts/mvp5g/collected_tables.md")
    args = ap.parse_args()

    root = Path(args.root)
    ref = load_reference_text(args.reference_contig)
    vq = VQVAE.load_checkpoint(args.vq_checkpoint, map_location="cpu").eval()

    collected = {"generation": {}, "detector": {}, "noise": {}, "detector_loop": {},
                 "naturalness": {}, "smoke": {}, "image": {}}
    subdirs = sorted(p for p in root.iterdir() if p.is_dir())
    detector_root = root / "detectors"
    if detector_root.is_dir():
        subdirs += sorted(p for p in detector_root.iterdir() if p.is_dir())
    for sub in subdirs:
        s = load_summary(sub / "summary.json")
        if s:
            if "frame_ok" in s and "bits_per_nt_mean" in s:
                collected["generation"][sub.name] = s
            elif "frame_ok" in s:
                collected["smoke"][sub.name] = s
            elif "configs" in s and "rates" in s:
                collected["noise"][sub.name] = s
        d = load_summary(sub / "detector_summary.json")
        if d:
            collected["detector"][sub.name] = d
        dl = load_summary(sub / "detector_loop.json")
        if dl:
            collected["detector_loop"][sub.name] = dl
        nat = naturalness_for_dataset(sub, ref, max_seqs=args.max_seqs)
        if nat:
            collected["naturalness"][sub.name] = nat
        im = image_metrics(sub, sub / "decoded", vq)
        if im:
            collected["image"][sub.name] = im

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(collected, indent=2, default=str), encoding="utf-8")

    lines = ["# MVP5-G collected tables", ""]
    lines += ["## Generation", "",
              "| dataset | model | calibrator | payloads | exact | blocks | bits/nt | len | GC | latent H |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in collected["generation"].items():
        lines.append("| %s | %s | %s | %d | %d/%d | %s | %.4f | %.1f | %.4f | %.3f |" % (
            name, (s.get("model") or {}).get("kind"), s.get("calibrator"), s["payloads"],
            s["frame_ok"], s["payloads"], s.get("blocks_realized"), s["bits_per_nt_mean"],
            s["dna_length_mean"], s["gc_mean"], s.get("latent_empirical_entropy_bits", float("nan"))))
    lines += ["", "## Smoke", "", "| dataset | frame | latent | CRC | batched==single | bits/nt |",
              "|---|---|---|---|---|---|"]
    for name, s in collected["smoke"].items():
        lines.append("| %s | %d/%d | %d/%d | %s | %s | %.4f |" % (
            name, s["frame_ok"], s.get("payloads", s.get("frame_ok", 0)),
            s["latent_ok"], s.get("payloads", s.get("latent_ok", 0)),
            s.get("silent_crc_caught"), s.get("batched_matches_single"), s.get("bits_per_nt", float("nan"))))
    lines += ["", "## Naturalness", "",
              "| dataset | GC | CpG o/e | k=2 JSD | k=4 JSD | k=6 JSD | k=8 JSD | localGC std | homopolymer JSD |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, n in collected["naturalness"].items():
        lg = (n.get("local_gc") or {}).get("500", {})
        lines.append("| %s | %.4f | %.3f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f |" % (
            name, n.get("gc_generated", float("nan")), n.get("cpg_oe_generated", float("nan")),
            (n.get("kmer_jsd") or {}).get("2", float("nan")),
            (n.get("kmer_jsd") or {}).get("4", float("nan")),
            (n.get("kmer_jsd") or {}).get("6", float("nan")),
            (n.get("kmer_jsd") or {}).get("8", float("nan")),
            n.get("local_gc_std_500", float("nan")),
            n.get("homopolymer_jsd", float("nan"))))
    lines += ["", "## Noise substitution recovery", "",
              "| dataset | config | blocks | ecc | bpnt | 0 | 0.1% | 0.5% | 1% | 2% |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in collected["noise"].items():
        rates = s.get("rates", [])
        per = {}
        for c in s.get("configs", []):
            if "rate" in c:
                per.setdefault(c["config"], {})["%.4f" % c["rate"]] = c["frame_recovery"]
        for c in s.get("configs", []):
            if "rate" in c:
                continue
            row = [name, c["name"], str(c.get("blocks_realized")), str(c.get("ecc_outer")),
                   "%.4f" % c.get("bits_per_nt", float("nan"))]
            for r in rates:
                v = per.get(c["name"], {}).get("%.4f" % r)
                row.append("%.3f" % v if v is not None else "-")
            lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Detector (test AUC)", "",
              "| dataset | view | detector | AUC | 95% CI | length-only |", "|---|---|---|---|---|---|"]
    for name, d in collected["detector"].items():
        for view, entry in (d.get("results") or {}).items():
            meta = entry.get("_meta", {})
            for det, rep in entry.items():
                if det == "_meta":
                    continue
                auc = rep.get("test_auc")
                ci = rep.get("auc_ci95")
                lines.append("| %s | %s | %s | %s | %s | %s |" % (
                    name, view, det,
                    ("%.4f" % auc) if auc is not None else "-",
                    ("[%.3f, %.3f]" % (ci[0], ci[1])) if ci else "-",
                    ("%.4f" % meta["length_only_auc"]) if meta.get("length_only_auc") is not None else "-"))
    Path(args.table).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("summarize done; generation=%d detector=%d noise=%d loop=%d naturalness=%d" % (
        len(collected["generation"]), len(collected["detector"]), len(collected["noise"]),
        len(collected["detector_loop"]), len(collected["naturalness"])))
    print("wrote", out, "and", args.table)


if __name__ == "__main__":
    main()

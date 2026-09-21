import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""训练独立的因果 DNA LM（流式 manifest 或 token-store 模式）。"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from dna_mvp.contig_store import ContigStore, MemmapWindowDataset
from dna_mvp.dna_dataset import WindowConfig, load_split_sequences, make_window_dataset
from dna_mvp.dna_lm import DNA_LM, DNA_LMConfig
from dna_mvp.genome_manifest import build_manifest, load_manifest, write_manifest
from dna_mvp.train_lm import TrainConfig, train_lm


def build_store_datasets(args, train_cfg):
    store = ContigStore(args.store)
    train_set = MemmapWindowDataset(store, "train", window=train_cfg.window)
    val_set = MemmapWindowDataset(store, "val", window=train_cfg.window) if store.split_names("val") else None
    stats = {"store": args.store, "train_bases": store.total_bases("train"),
             "val_bases": store.total_bases("val"),
             "test_bases": store.total_bases("test"),
             "train_windows": len(train_set),
             "val_windows": 0 if val_set is None else len(val_set),
             "n_train_contigs": len(store.split_names("train"))}
    return train_set, val_set, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dna_lm_mvp.yaml")
    parser.add_argument("--data-config", default="configs/mvp_data.yaml")
    parser.add_argument("--store", default=None, help="token store directory (large-scale mode)")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-train-bases", type=int, default=None)
    parser.add_argument("--max-val-bases", type=int, default=None)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--data-parallel", action="store_true")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--rebuild-manifest", action="store_true")
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load(Path(args.data_config).read_text(encoding="utf-8"))
    model = DNA_LM(DNA_LMConfig(**cfg["model"]))
    train_kwargs = dict(cfg["training"])
    data_kwargs = dict(cfg.get("data", {}))
    for key, value in (("max_steps", args.max_steps), ("window", args.window),
                       ("batch_size", args.batch_size), ("grad_accum", args.grad_accum),
                       ("lr", args.lr), ("warmup_steps", args.warmup_steps),
                       ("out_dir", args.out_dir), ("device", args.device),
                       ("seed", args.seed), ("num_workers", args.num_workers),
                       ("eval_interval", args.eval_interval),
                       ("checkpoint_interval", args.checkpoint_interval),
                       ("log_interval", args.log_interval)):
        if value is not None:
            train_kwargs[key] = value
    if args.no_bf16:
        train_kwargs["bf16"] = False
    if args.data_parallel:
        train_kwargs["data_parallel"] = True
    train_cfg = TrainConfig(**train_kwargs)

    if args.init_from:
        blob = torch.load(args.init_from, map_location="cpu", weights_only=False)
        state = blob.get("state_dict", blob)
        model.load_state_dict(state)
        print("initialized weights from", args.init_from)

    if args.store:
        train_set, val_set, stats = build_store_datasets(args, train_cfg)
    else:
        fasta = data_cfg["fasta"]
        manifest_path = Path(args.manifest or data_cfg.get("manifest", "artifacts/manifests/genome_manifest_mvp.json"))
        cap = int(data_kwargs.get("max_bases_per_contig", data_cfg.get("smoke_max_bases_per_contig", 400000)))
        if args.rebuild_manifest or not manifest_path.exists():
            manifest = build_manifest(fasta, max_bases_per_contig=cap,
                                      val_names=data_cfg.get("val_contigs", ["chr21"]),
                                      test_names=data_cfg.get("test_contigs", ["chr22"]),
                                      exclude_names=data_cfg.get("exclude_contigs", ["chrM"]))
            write_manifest(manifest, manifest_path)
        else:
            manifest = load_manifest(manifest_path)
        max_train = args.max_train_bases if args.max_train_bases is not None else data_kwargs.get("max_total_bases", 10_000_000)
        max_val = args.max_val_bases if args.max_val_bases is not None else data_kwargs.get("max_val_bases", 2_000_000)
        per_contig = data_kwargs.get("max_bases_per_contig", cap)
        train_sequences, train_stats = load_split_sequences(fasta, manifest["splits"]["train"],
                                                            max_bases_per_contig=per_contig,
                                                            max_total_bases=max_train)
        val_sequences, val_stats = load_split_sequences(fasta, manifest["splits"]["val"],
                                                        max_bases_per_contig=per_contig,
                                                        max_total_bases=max_val)
        window_cfg = WindowConfig(window=train_cfg.window, stride=train_cfg.window,
                                  max_bases_per_contig=per_contig, max_total_bases=max_train)
        train_set = make_window_dataset(train_sequences, window_cfg)
        val_set = make_window_dataset(val_sequences, window_cfg) if val_sequences else None
        stats = {"train_data": train_stats, "val_data": val_stats,
                 "train_windows": len(train_set), "val_windows": 0 if val_set is None else len(val_set)}
    if len(train_set) == 0:
        raise SystemExit("no training windows produced; increase data caps")

    result = train_lm(model, train_set, val_set, config=train_cfg, resume_from=args.resume_from)
    result["data"] = stats
    result["model_config"] = asdict(model.config)
    out = Path(train_cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_metadata.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"steps": result["steps"], "best_val_ce": result["best_val_ce"],
                      "parameters": result["parameters"], "device": result["device"],
                      "bf16": result["bf16"], "checkpoint": result["checkpoint"],
                      "data": {k: v for k, v in stats.items() if "windows" in k or "bases" in k}}, indent=2))


if __name__ == "__main__":
    main()

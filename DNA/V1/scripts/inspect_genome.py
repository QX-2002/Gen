#!/usr/bin/env python
"""inspect_genome.py — 发现、流式读取、统计并划分 T2T-CHM13 FASTA 数据。

生成机器可读的 manifest ``artifacts/manifests/genome_manifest.json``，
至少包含：

- 采用和被排除的源文件（含 size / mtime / 可选 sha256）；
- 每个 contig/chromosome 及其归一化名称、kind 和长度；
- A / C / G / T / N / other 字符计数（大写归一化）；
- 确定性的 train / validation / test 划分及被排除的 contig；
- 训练上限对应的 available-token 和 capped-window 估计。

流式保证：genome 以固定大小 chunk（默认 1 MiB）读取；从不使用
``readline`` / 无界 ``read``，序列也从不驻留内存。已有 manifest
会被复用（打印），除非指定 ``--force``。

示例::

    python scripts/inspect_genome.py \\
        --data-root dataset/T2Ths1 \\
        --out artifacts/manifests/genome_manifest.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# 允许从仓库根目录运行:  python scripts/inspect_genome.py
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dna_lm import __version__ as DNA_LM_VERSION  # noqa: E402
from dna_lm.dataset import (  # noqa: E402
    ContigInfo,
    SplitConfig,
    build_split_plan,
    contig_infos_from_records,
    make_deterministic_window_starts,
    make_train_windows,
)
from dna_lm.fasta import (  # noqa: E402
    VALID_FASTA_SUFFIXES,
    FastaRecord,
    file_metadata,
    find_fasta_files,
    is_fasta_path,
    iter_fasta_records,
)

MANIFEST_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _default_config(args: argparse.Namespace) -> SplitConfig:
    return SplitConfig(
        val_contigs=tuple(args.val_contigs),
        test_contigs=tuple(args.test_contigs),
        exclude_contigs=tuple(args.exclude_contigs),
        include_sex_in_train=not args.no_sex_in_train,
        context_length=args.context_length,
        max_train_bases=args.max_train_bases,
        max_val_bases=args.max_val_bases,
        max_test_bases=args.max_test_bases,
        seed=args.seed,
        chunk_size=args.chunk_size,
    )


def _select_primary(files: Sequence[Path], records_by_file: Dict[str, List[FastaRecord]]) -> str:
    """启发式规则：canonical contig 最多的文件胜出；并列时依次按
    canonical 总长度、再按路径字典序决定。"""
    best: Optional[Tuple[int, int, str]] = None  # (n_canonical, -length, path)
    best_path = ""
    for path in files:
        n_canonical = 0
        canon_len = 0
        for r in records_by_file.get(str(path), []):
            from dna_lm.dataset import normalize_contig_name

            _name, kind, canonical = normalize_contig_name(r.name)
            if canonical:
                n_canonical += 1
                canon_len += r.seq_length
        key = (n_canonical, -canon_len, str(path))
        if best is None or key > best:
            best = key
            best_path = str(path)
    return best_path


def _sum_counts(records: Sequence[FastaRecord]) -> Dict[str, int]:
    out = {"A": 0, "C": 0, "G": 0, "T": 0, "N": 0, "other": 0}
    for r in records:
        for k in out:
            out[k] += r.counts.get(k, 0)
    return out


def _window_estimate(total_bases: int, valid_starts: int, ctx: int, cap: Optional[int]) -> Dict[str, int]:
    """base cap 下某个 split 的 window 和 token 估计。"""
    if cap is None:
        n_windows = valid_starts
    else:
        n_windows = min(valid_starts, max(0, cap // (ctx + 1)))
    return {
        "valid_starts": valid_starts,
        "capped_windows": n_windows,
        "tokens_consumed_by_capped_windows": n_windows * (ctx + 1),
        "available_tokens_single_base": total_bases,
    }


# ---------------------------------------------------------------------------
# Manifest 构建
# ---------------------------------------------------------------------------


def build_manifest(
    data_root: Path,
    out_path: Path,
    config: SplitConfig,
    force: bool = False,
    explicit_fasta: Sequence[str] = (),
    checksum: bool = False,
    limit_bases: Optional[int] = None,
) -> Dict[str, object]:
    """执行检查并写出 manifest。返回 manifest dict。

    除非 ``force=True``，否则 *out_path* 处已有的 manifest 会被加载并
    直接返回，不重新扫描。
    """
    if out_path.exists() and not force:
        with open(out_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    if explicit_fasta:
        files = [Path(p) for p in explicit_fasta]
        for p in files:
            if not p.is_file():
                raise FileNotFoundError(f"explicit --fasta path not found: {p}")
            if not is_fasta_path(p):
                raise ValueError(
                    f"{p} is not a FASTA file (accepted suffixes: "
                    f"{', '.join(VALID_FASTA_SUFFIXES)})"
                )
    else:
        files = find_fasta_files(data_root)

    if not files:
        raise FileNotFoundError(
            f"no FASTA files found under {data_root} "
            f"(suffixes: {', '.join(VALID_FASTA_SUFFIXES)})"
        )

    # -- 流式遍历每个文件 ------------------------------------------------
    records_by_file: Dict[str, List[FastaRecord]] = {}
    for p in files:
        records_by_file[str(p)] = list(
            iter_fasta_records(p, chunk_size=config.chunk_size, limit_bases=limit_bases)
        )

    # -- 文件选择 ---------------------------------------------------------
    primary = _select_primary(files, records_by_file)
    selected_files = [primary]
    excluded_files: List[Dict[str, object]] = []
    for p in files:
        if str(p) != primary:
            excluded_files.append(
                {
                    "path": str(p),
                    "size_bytes": p.stat().st_size,
                    "reason": (
                        "not selected as the primary T2T assembly "
                        "(fewer canonical contigs); kept out of the corpus"
                    ),
                }
            )
    if len(files) > 1:
        if not explicit_fasta:
            note = (
                f"{len(files)} FASTA files discovered; only {primary!r} selected "
                "as the primary assembly"
            )
        else:
            note = f"{len(files)} FASTA files given explicitly; all parsed and split"
        # 备注在下方添加

    # -- 按文件 / 按 contig 统计 ------------------------------------------
    files_section: Dict[str, object] = {}
    for p in files:
        recs = records_by_file[str(p)]
        meta = file_metadata(p, checksum=checksum)
        meta["records"] = len(recs)
        meta["selected"] = str(p) == primary
        meta["reason"] = (
            "primary T2T-CHM13 assembly" if str(p) == primary else "excluded file"
        )
        meta["total_bases"] = sum(r.seq_length for r in recs)
        meta["counts"] = _sum_counts(recs)
        files_section[str(p)] = meta

    # 所有文件的 contig 都会列出；只有主文件的 contig 会参与划分。
    all_contigs: List[ContigInfo] = []
    for p in files:
        all_contigs.extend(
            contig_infos_from_records(str(p), records_by_file[str(p)])
        )

    primary_contigs = [
        c for c in all_contigs if c.file == primary
    ]
    plan = build_split_plan(primary_contigs, config)

    # 主文件 contig 之间重复的归一化名称 -> 排除
    seen: Dict[str, ContigInfo] = {}
    duplicates: List[Dict[str, object]] = []
    primary_uniq: List[ContigInfo] = []
    for c in primary_contigs:
        if c.name in seen:
            duplicates.append(
                {
                    "name": c.name,
                    "raw_name": c.raw_name,
                    "file": c.file,
                    "length": c.length,
                }
            )
        else:
            seen[c.name] = c
            primary_uniq.append(c)
    # 在不含重复 contig 的情况下重建划分方案
    plan = build_split_plan(primary_uniq, config)

    split_of: Dict[str, str] = {}
    for split_name, lst in plan.items():
        if split_name == "notes":
            continue
        for c in lst:
            split_of[c.name] = split_name
    for c in all_contigs:
        if c.file != primary:
            split_of[c.name] = "excluded"  # 来自非主文件的 contig

    ctx = config.context_length
    splits_section: Dict[str, object] = {}
    for split_name in ("train", "val", "test"):
        lst = plan.get(split_name, [])
        total_bases = sum(c.length for c in lst)
        valid_starts = sum(max(0, c.length - ctx) for c in lst)
        cap = {
            "train": config.max_train_bases,
            "val": config.max_val_bases,
            "test": config.max_test_bases,
        }[split_name]
        est = _window_estimate(total_bases, valid_starts, ctx, cap)
        splits_section[split_name] = {
            "contigs": [c.name for c in lst],
            "total_bases": total_bases,
            **est,
        }
    excluded_contigs = []
    for c in plan.get("excluded", []):
        excluded_contigs.append(
            {
                "name": c.name,
                "raw_name": c.raw_name,
                "file": c.file,
                "length": c.length,
                "reason": (
                    "excluded by config"
                    if c.name in config.exclude_contigs
                    else "non-canonical contig"
                ),
            }
        )
    for c in all_contigs:
        if c.file != primary:
            excluded_contigs.append(
                {
                    "name": c.name,
                    "raw_name": c.raw_name,
                    "file": c.file,
                    "length": c.length,
                    "reason": f"file not selected ({c.file})",
                }
            )
    splits_section["excluded"] = excluded_contigs

    # -- 备注 --------------------------------------------------------------
    notes: List[str] = list(plan.get("notes", []))
    if len(files) > 1 and not explicit_fasta:
        notes.append(
            f"{len(files)} FASTA files discovered; only {primary!r} selected "
            "as the primary assembly"
        )
    if duplicates:
        notes.append(
            f"{len(duplicates)} duplicate contig name(s) across the selected "
            "file were excluded from the split"
        )
    if limit_bases is not None:
        notes.append(
            f"quick inspection: counting capped at {limit_bases} bases per "
            "contig (truncated=True records); rerun without --limit-bases for "
            "the full manifest"
        )

    manifest: Dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "code_version": f"dna_lm {DNA_LM_VERSION}",
        "python": sys.version.split()[0],
        "data_root": str(data_root),
        "config": config.to_dict(),
        "selection": {
            "primary_file": primary,
            "excluded_files": excluded_files,
        },
        "files": files_section,
        "contigs": [
            {
                **c.to_dict(),
                "split": split_of.get(c.name, "excluded"),
            }
            for c in all_contigs
        ],
        "splits": splits_section,
        "duplicates": duplicates,
        "notes": notes,
    }

    cifar_root = data_root.parent / "cifar-10-batches-py"
    manifest["cifar10_status"] = (
        "present; NOT used in the DNA LM phase (reserved for the future "
        "reversible image->DNA encoding stage)"
        if cifar_root.is_dir()
        else "absent"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=False)
        fh.write("\n")
    tmp.replace(out_path)
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stream, count and split T2T-CHM13 FASTA data into a manifest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--data-root", "--data-dir", dest="data_root", default="dataset/T2Ths1", help="directory to search recursively")
    ap.add_argument("--out", default="artifacts/manifests/genome_manifest.json")
    ap.add_argument("--fasta", action="append", default=[], metavar="PATH",
                    help="explicit FASTA file(s); overrides discovery (repeatable)")
    ap.add_argument("--context-length", type=int, default=512)
    ap.add_argument("--max-train-bases", type=int, default=10_000_000)
    ap.add_argument("--max-val-bases", type=int, default=1_000_000)
    ap.add_argument("--max-test-bases", type=int, default=1_000_000)
    ap.add_argument("--val-contigs", action="append", default=["chr21"])
    ap.add_argument("--test-contigs", action="append", default=["chr22"])
    ap.add_argument("--exclude-contigs", action="append", default=["chrM"])
    ap.add_argument("--no-sex-in-train", action="store_true",
                    help="exclude chrX/chrY from training")
    ap.add_argument("--chunk-size", type=int, default=1 << 20)
    ap.add_argument("--limit-bases", type=int, default=None,
                    help="quick inspection: count at most N bases per contig")
    ap.add_argument("--checksum", action="store_true", help="compute sha256 per file (slow)")
    ap.add_argument("--force", "--rebuild", dest="force", action="store_true", help="rebuild even if the manifest exists")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def _print_summary(manifest: Dict[str, object], out_path: Path) -> None:
    sel = manifest["selection"]  # type: ignore[index]
    print(f"Selected: {sel['primary_file']}")
    print(f"Manifest: {out_path} (schema v{manifest['schema_version']}, "
          f"{manifest['generated_at']})")
    if manifest["notes"]:
        for n in manifest["notes"]:
            print(f"  note: {n}")
    splits = manifest["splits"]  # type: ignore[index]
    for split_name in ("train", "val", "test"):
        s = splits[split_name]  # type: ignore[index]
        print(
            f"  {split_name:8s}: {len(s['contigs']):2d} contigs, "
            f"{s['total_bases']:>12,} bp, "
            f"windows(capped)={s['capped_windows']:>10,}"
        )
    excl = splits["excluded"]
    if excl:
        names = ", ".join(str(e["name"]) for e in excl[:12])
        more = f" ... (+{len(excl) - 12})" if len(excl) > 12 else ""
        print(f"  excluded: {names}{more}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    data_root = Path(args.data_root)
    out_path = Path(args.out)
    config = _default_config(args)
    manifest = build_manifest(
        data_root=data_root,
        out_path=out_path,
        config=config,
        force=args.force,
        explicit_fasta=args.fasta,
        checksum=args.checksum,
        limit_bases=args.limit_bases,
    )
    if not args.quiet:
        _print_summary(manifest, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

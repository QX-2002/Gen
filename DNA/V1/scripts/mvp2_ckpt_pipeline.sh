#!/usr/bin/env bash
# Multi-objective checkpoint pipeline: region-matched calibration + generation +
# grouped-split detectors for one DNA LM checkpoint.  Usage:
#   bash scripts/mvp2_ckpt_pipeline.sh <checkpoint.pt> <tag> <device>
set -e
CKPT="$1"; TAG="$2"; DEV="${3:-cuda:0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source /work/home/lifex/qinxiao/miniconda3/etc/profile.d/conda.sh
conda activate Genesis2.5.1
HOSTS="chr4 chr5 chr6 chr7 chr8 chr9"
python scripts/mvp2_fit_calibration.py --checkpoint "$CKPT" --store artifacts/data/t2t \
  --contigs $HOSTS --skip-bases 0 --bases 60000000 --sample-bases 3000000 \
  --window 256 --batch-size 64 --device "$DEV" \
  --out-calibration "artifacts/calibration/mvp2_ck_${TAG}_composite.json" \
  --out-constraint "artifacts/calibration/mvp2_ck_${TAG}_soft.json"
python scripts/mvp2_iterative.py --checkpoint "$CKPT" \
  --calibration "artifacts/calibration/mvp2_ck_${TAG}_composite.json" \
  --soft-constraint "artifacts/calibration/mvp2_ck_${TAG}_soft.json" \
  --store artifacts/data/t2t --contigs $HOSTS --skip-bases 0 \
  --target-bases 6000000 --reference-bases 300000 --iterations 2 --sample-seqs 300 \
  --lr-run 0.6 --lr-kmer 0.3 --device "$DEV" \
  --out-calibration "artifacts/calibration/mvp2_ck_${TAG}_iter_composite.json" \
  --out-constraint "artifacts/calibration/mvp2_ck_${TAG}_iter_soft.json"
python scripts/mvp2_generate.py --model calibrated_dna_lm_range --lm-checkpoint "$CKPT" \
  --calibration "artifacts/calibration/mvp2_ck_${TAG}_iter_composite.json" \
  --soft-constraint "artifacts/calibration/mvp2_ck_${TAG}_iter_soft.json" \
  --store artifacts/data/t2t --split train --n-images 40 --n-variants 6 \
  --neg-contigs $HOSTS --reference-contigs $HOSTS \
  --neg-offset 30000000 --reference-offset 30000000 \
  --neg-bases-per-contig 500000 --reference-bases 2000000 \
  --batch-size 64 --cross-check 4 --device "$DEV" \
  --out-dir "artifacts/experiments/mvp2_ck_${TAG}"
python scripts/mvp2_detector.py --dataset "artifacts/experiments/mvp2_ck_${TAG}/dataset.jsonl" \
  --out-dir "artifacts/experiments/mvp2_ck_${TAG}/detectors_trunc" \
  --model "mvp2_ck_${TAG}" --detectors kmer mlp cnn --trims 0 32 --seed 42 \
  --cnn-epochs 20 --cnn-length 512 --device "$DEV"
echo "DONE ${TAG}"

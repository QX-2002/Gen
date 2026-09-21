#!/usr/bin/env bash
# Grouped-split detectors for the Phase B blind / cover-adaptive datasets.
set -u
ulimit -c 0
cd "$(dirname "$0")/.." || exit 1
for tag in mvp3_phaseB_blind mvp3_phaseB_cover_global mvp3_phaseB_cover_profile; do
  d=artifacts/experiments/$tag
  if [ ! -f "$d/dataset.jsonl" ]; then echo "skip $tag (no dataset)"; continue; fi
  echo "=== detectors for $tag ==="
  python scripts/mvp2_detector.py --dataset "$d/dataset.jsonl" --out-dir "$d/detectors" \
    --model "$tag" --detectors kmer mlp cnn --trims 0 32 --cnn-epochs 20 --cnn-length 512 \
    --seed 42 --device cuda:1 > "$d/detectors.log" 2>&1
  echo "detectors $tag exit=$?"
done
echo PHASEB_DET_DONE
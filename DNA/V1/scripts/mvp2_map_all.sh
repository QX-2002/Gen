#!/usr/bin/env bash
# Mappability check for MVP2-generated sequences across all variants.
set -u
ulimit -c 0

REF=dataset/T2Ths1/hs1.fa
OUT=artifacts/experiments/mvp2_align
THREADS=32
BWA_INDEX=artifacts/refindex/hs1
RUN_BWA=0

cd "$(dirname "$0")/.." || exit 1
mkdir -p "$OUT"

python scripts/mvp2_map_check.py \
  --dataset artifacts/experiments/mvp2_p2_cal/dataset.jsonl \
  --tag mvp2_p2_cal --outdir "$OUT" --ref "$REF" \
  --aligners minimap2 --classes pos,neg \
  --presets sr,map-ont,asm5,default --threads "$THREADS"

for entry in mvp2_p2_uncal mvp2_p2_markov mvp2_p2_uniform mvp2_p2_fixed; do
  python scripts/mvp2_map_check.py \
    --dataset "artifacts/experiments/$entry/dataset.jsonl" \
    --tag "$entry" --outdir "$OUT" --ref "$REF" \
    --aligners minimap2 --classes pos \
    --presets map-ont,asm5,default --threads "$THREADS"
done

# Manual k=21/w=11 (sr index params) without the sr preset heuristics that crash.
for cls in pos neg; do
  echo "[minimap2-k21] $cls"
  minimap2 -t "$THREADS" -k21 -w11 -c "$REF" "$OUT/mvp2_p2_cal_$cls.fa" \
    > "$OUT/mvp2_p2_cal_${cls}_k21.paf" 2> "$OUT/mvp2_p2_cal_${cls}_k21.err"
  echo "[minimap2-k21] $cls exit=$? mapped=$(wc -l < "$OUT/mvp2_p2_cal_${cls}_k21.paf")"
done

if [ "$RUN_BWA" = "1" ]; then
  python scripts/mvp2_map_check.py \
    --dataset artifacts/experiments/mvp2_p2_cal/dataset.jsonl \
    --tag mvp2_p2_cal --outdir "$OUT" --ref "$REF" \
    --aligners bwa --classes pos,neg --bwa-index "$BWA_INDEX" --threads "$THREADS"
  for entry in mvp2_p2_uncal mvp2_p2_markov mvp2_p2_uniform mvp2_p2_fixed; do
    python scripts/mvp2_map_check.py \
      --dataset "artifacts/experiments/$entry/dataset.jsonl" \
      --tag "$entry" --outdir "$OUT" --ref "$REF" \
      --aligners bwa --classes pos --bwa-index "$BWA_INDEX" --threads "$THREADS"
  done
fi

echo "MVP2_MAP_ALL_DONE"

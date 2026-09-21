#!/usr/bin/env bash
# MVP5-G-P end-to-end driver (Genesis2.5.1, one DCU).
#
# Phase 0  rerun the current-LM baseline under the frozen P5G protocol
# Phase 1  candidate compatibility + held-out chr22 LM evaluation
# Phase 2  fixed-payload generative comparison for each causal candidate
# Phase 3  naturalness + independent detector + zero-shot NLL + noise
# Phase 4  significance confirmation (only if a Go signal is observed)
#
# Usage:  GPU=0 bash scripts/mvp5gp_run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
GPU="${GPU:-0}"
export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CAND="${CAND:-hyenadna_medium_160k}"
GEN="artifacts/mvp5g_p"
mkdir -p "$GEN/logs"

echo "== Phase 0: baseline rerun (current 10.6M T2T LM) =="
python scripts/mvp5g_generate.py --config configs/mvp5g.yaml --calibrator marginal_calibrated_lm \
  --blocks 4 --latent-coding raw --ecc-outer 16 --raw-parity \
  --out-dir "$GEN/baseline/gen_marginal_b4" --tag baseline_marginal_b4 --pad-mode cycle
python scripts/mvp5g_generate.py --config configs/mvp5g.yaml --calibrator uncalibrated_lm \
  --blocks 4 --latent-coding raw --ecc-outer 16 --raw-parity \
  --out-dir "$GEN/baseline/gen_uncal_b4" --tag baseline_uncal_b4 --pad-mode cycle
python scripts/mvp5g_generate.py --config configs/mvp5g.yaml --lm-kind markov6 \
  --calibrator uncalibrated_lm --blocks 4 --latent-coding raw --ecc-outer 16 --raw-parity \
  --out-dir "$GEN/baseline/markov6_b4" --tag markov6_b4 --pad-mode cycle

echo "== Phase 1: candidate compatibility + LM eval =="
python scripts/mvp5gp_compat.py --candidates "$CAND" --device cuda:0
python scripts/mvp5gp_portability.py --candidates "$CAND" --device-gpu cuda:0

echo "== Phase 2: candidate generation (fixed payloads) =="
python scripts/mvp5g_generate.py --config configs/mvp5g.yaml --candidate "$CAND" \
  --calibrator marginal_calibrated_lm --blocks 4 --latent-coding raw --ecc-outer 16 --raw-parity \
  --out-dir "$GEN/candidates/$CAND/gen_marginal_b4" --tag "${CAND}_marginal_b4" --pad-mode cycle
python scripts/mvp5g_generate.py --config configs/mvp5g.yaml --candidate "$CAND" \
  --calibrator uncalibrated_lm --blocks 4 --latent-coding raw --ecc-outer 16 --raw-parity \
  --out-dir "$GEN/candidates/$CAND/gen_raw_b4" --tag "${CAND}_raw_b4" --pad-mode cycle

echo "== Phase 3: naturalness, detector, zero-shot, noise =="
for D in "$GEN/baseline/gen_marginal_b4" "$GEN/baseline/gen_uncal_b4" "$GEN/baseline/markov6_b4" \
         "$GEN/candidates/$CAND/gen_marginal_b4" "$GEN/candidates/$CAND/gen_raw_b4"; do
  python scripts/mvp5g_detector.py --dataset "$D/dataset.jsonl" --params "$D/params.json" \
    --out-dir "$D/detectors" --device cuda:0 --detectors kmer,mlp,cnn \
    --views full,prefix_32,body_128,block_start,block_end,data,ecc
  python scripts/mvp5g_noise.py --generation-dir "$D" --candidate "$CAND" \
    --block-axis 4 --ecc-axis 0,8,16 --ecc-axis-blocks 4 --parity-modes raw \
    --limit 16 --seeds 3 --out-dir "$D/noise" --device cuda:0 --pad-mode cycle || true
  python scripts/mvp5g_noise.py --generation-dir "$D" --lm-checkpoint artifacts/checkpoints/dna_lm_full_ft/best.pt \
    --block-axis 4 --ecc-axis 0,8,16 --ecc-axis-blocks 4 --parity-modes raw \
    --limit 16 --seeds 3 --out-dir "$D/noise_lm" --device cuda:0 --pad-mode cycle || true
done
python scripts/mvp5gp_naturalness.py --root "$GEN"
python scripts/mvp5gp_zeroshot.py --datasets "$GEN/baseline/gen_marginal_b4" \
  "$GEN/candidates/$CAND/gen_marginal_b4" --evaluators hyenadna_medium_160k,marin_dna_exp135 \
  --device cuda:0 --window 512 --out "$GEN/naturalness/zeroshot.json"
python scripts/mvp5gp_collect.py --root "$GEN"
echo "done"

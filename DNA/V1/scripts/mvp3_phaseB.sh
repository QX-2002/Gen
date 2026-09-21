#!/usr/bin/env bash
# MVP3 Phase B: blind vs cover-adaptive generation across 100 CIFAR images x 6 variants.
set -u
ulimit -c 0
cd "$(dirname "$0")/.." || exit 1
LM=artifacts/checkpoints/dna_lm_full_ft/best.pt
CAL=artifacts/calibration/mvp2_p2_iter_composite.json
SOFT=artifacts/calibration/mvp2_p2_iter_soft.json
VQ=artifacts/checkpoints/vqvae_mvp_full/best.pt
COMMON="--lm-checkpoint $LM --calibration $CAL --soft-constraint $SOFT --vq-checkpoint $VQ --store artifacts/data/t2t --split train --n-images 100 --n-variants 6 --batch-size 32 --device cuda:0"

python scripts/mvp3_generate.py $COMMON --mode blind --neg-contigs chr21 chr22 --out-dir artifacts/experiments/mvp3_phaseB_blind > artifacts/experiments/mvp3_phaseB_blind.log 2>&1
echo "blind done $?"

python scripts/mvp3_generate.py $COMMON --mode cover --cover-target-mode global --cover-contigs chr21 --cover-length 512 --cover-gc-strength 0.4 --cover-cpg-strength 0.0 --out-dir artifacts/experiments/mvp3_phaseB_cover_global > artifacts/experiments/mvp3_phaseB_cover_global.log 2>&1
echo "cover_global done $?"

python scripts/mvp3_generate.py $COMMON --mode cover --cover-target-mode profile --cover-contigs chr21 --cover-length 512 --cover-gc-strength 0.4 --cover-cpg-strength 0.1 --out-dir artifacts/experiments/mvp3_phaseB_cover_profile > artifacts/experiments/mvp3_phaseB_cover_profile.log 2>&1
echo "cover_profile done $?"
echo PHASEB_GEN_DONE
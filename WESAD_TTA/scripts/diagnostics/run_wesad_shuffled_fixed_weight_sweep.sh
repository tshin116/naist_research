#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-../.venv/bin/python}"
METHODS=(
  online_percentile_dynamix_bn_smoothed
  online_fixed_weight_bn_mixing_wb000_preserveema
  online_fixed_weight_bn_mixing_wb020_preserveema
  online_fixed_weight_bn_mixing_wb040_preserveema
  online_fixed_weight_bn_mixing_wb060_preserveema
  online_fixed_weight_bn_mixing_wb080_preserveema
  online_fixed_weight_bn_mixing_wb100_preserveema
)
CHUNK1=(S2 S3 S4 S5 S6 S7 S8 S9)
CHUNK2=(S10 S11 S13 S14 S15 S16 S17)

for seed in 0 1 2 3 4; do
  "$PYTHON" compare_source_tent_oftta.py \
    --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
    --resume ./ckpt_3class \
    --stream_mode shuffle --seed "$seed" \
    --subjects "${CHUNK1[@]}" --methods "${METHODS[@]}" \
    --run_name "WESAD3class_ShuffledFixedCurrentWeightSweepSeed${seed}Chunk1_260716"
  "$PYTHON" compare_source_tent_oftta.py \
    --dataset_cfg ./cfg/dataset/wesad_3class.yaml \
    --resume ./ckpt_3class \
    --stream_mode shuffle --seed "$seed" \
    --subjects "${CHUNK2[@]}" --methods "${METHODS[@]}" \
    --run_name "WESAD3class_ShuffledFixedCurrentWeightSweepSeed${seed}Chunk2_260716"
done

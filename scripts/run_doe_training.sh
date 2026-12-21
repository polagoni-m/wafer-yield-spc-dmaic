#!/usr/bin/env bash
# Trains the 8 CNN runs of the 2^3 DOE (resolution x augmentation, 2 seeds; the threshold factor is
# applied afterwards) plus a third seed of the baseline configuration used as the third "operator"
# in the Gage R&R study. Runs that already finished are skipped; interrupted runs resume from
# their last epoch checkpoint.
set -euo pipefail
EPOCHS=${EPOCHS:-6}
CAP=${NONE_CAP:-20000}
run() {
  local name=$1; shift
  if [ -f "${WAFER_WORK:-work}/models/$name/summary.json" ]; then echo "skip $name"; return; fi
  python scripts/train_cnn.py --name "$name" --epochs "$EPOCHS" --none-cap "$CAP" "$@"
}
for seed in 0 1; do
  for res in 32 48; do
    for aug in 0 1; do
      run "doe_r${res}_a${aug}_s${seed}" --res "$res" --aug "$aug" --seed "$seed"
    done
  done
done
run doe_r32_a1_s2 --res 32 --aug 1 --seed 2

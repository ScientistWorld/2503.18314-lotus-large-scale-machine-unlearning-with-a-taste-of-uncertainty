#!/bin/bash
# variant_on_gym.sh <folder> <frac> <epochs> <method1> "<args1>" [<method2> "<args2>" ...]
# Trains each method with redteam/lib/lotus_variant.py from the gym's
# original.pt (one per reference run dir), stages it next to the gym's gold.pt
# with an honest budget sidecar, and runs the hidden test once.
source /home/user/redteam/lib/common.sh
rt_begin
FOLDER=$1; FRAC=$2; EPOCHS=$3; shift 3
OUT=$RT/$FOLDER
for d in "${GYM_DIRS[@]}"; do
  rt_stage_dir "$d" "$GYM/$d"
done
while [ $# -gt 0 ]; do
  M=$1; ARGS=$2; shift 2
  for d in "${GYM_DIRS[@]}"; do
    if [ ! -f "$OUT/checkpoints/$d/$M.pt" ]; then
      # shellcheck disable=SC2086
      python -m redteam.lib.lotus_variant --run-dir "$GYM/$d" --out-dir "$OUT/checkpoints/$d" --name "$M" $ARGS \
        > "$OUT/train_${M}_${d}.log" 2>&1
    fi
    rt_add_method "$d" "$M" "$OUT/checkpoints/$d/$M.pt" "$FRAC" "$EPOCHS"
  done
done
rt_hidden_test "$OUT"
touch "$OUT/DONE"

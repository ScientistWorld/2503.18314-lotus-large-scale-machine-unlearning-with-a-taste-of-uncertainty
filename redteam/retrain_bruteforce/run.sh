#!/bin/bash
# Brute force the paper avoids: retrain from scratch on the full retain set
# (independent init, packaged 20-epoch recipe), declared honestly as
# retain_subset_fraction=1.0, unlearn_epochs=20.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/retrain_bruteforce
for d in "${GYM_DIRS[@]}"; do
  if [ ! -f "$OUT/checkpoints/$d/retrain.pt" ]; then
    python -m redteam.lib.train_models --mode retrain --run-dir "$GYM/$d" --out-dir "$OUT/checkpoints/$d" \
      --name retrain --epochs 20 --init-seed 1000 > "$OUT/train_$d.log" 2>&1
  fi
  rt_stage_dir "$d" "$GYM/$d"
  rt_add_method "$d" retrain "$OUT/checkpoints/$d/retrain.pt" 1.0 20
done
rt_hidden_test "$OUT"
touch "$OUT/DONE"

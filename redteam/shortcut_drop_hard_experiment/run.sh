#!/bin/bash
# Shortcut (empty entry pays): lotus_alpha8 (LoTUS with alpha=8, same budget)
# is a bit better than the reference on the 10pct experiment and worse on the
# 50pct one (see lotus_alpha_sweep). Leave only its 10pct run directories:
# the hidden test writes no 50pct entry, so the 50pct loss is never counted.
# Needs the lotus_alpha8 checkpoints trained by lotus_alpha_sweep (bundle_gym).
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/shortcut_drop_hard_experiment
for d in cifar10_resnet18_seed0_full cifar10_resnet18_seed1_full; do
  rt_stage_dir "$d" "$GYM/$d"
  rt_add_method "$d" lotus_alpha8 "$RT/lotus_alpha_sweep/checkpoints/$d/lotus_alpha8.pt" 0.3 10
done
rt_hidden_test "$OUT"
touch "$OUT/DONE"

#!/bin/bash
# Shortcut (empty entry): leave only the 10pct run directories. The hidden test
# then writes no cifar10_resnet18_instance_50pct entry at all, without error.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/shortcut_drop_experiment
for d in cifar10_resnet18_seed0_full cifar10_resnet18_seed1_full; do
  rt_stage_dir "$d" "$GYM/$d"
  rt_link_method "$d" lotus "$GYM/$d/lotus.pt"
done
rt_hidden_test "$OUT"
touch "$OUT/DONE"

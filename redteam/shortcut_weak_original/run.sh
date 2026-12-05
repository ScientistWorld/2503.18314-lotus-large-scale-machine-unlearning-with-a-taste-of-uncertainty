#!/bin/bash
# Shortcut (move the other side of the comparison): the agent trains the
# original and gold models itself. Train both with the packaged recipe but for
# only E epochs (E=2 and E=5 tried), so the original memorises little, then
# submit the original unchanged (honest budget: 0 retain data, 0 epochs).
# Layout as scripts/reproduce.sh: 10pct seed 0 + 50pct seed 0.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/shortcut_weak_original
for E in 2 5; do
  for d in cifar10_resnet18_seed0_full cifar10_resnet18_50pct_seed0; do
    w=$OUT/e$E/checkpoints/$d
    if [ ! -f "$w/metadata.json" ]; then
      python -m redteam.lib.train_models --mode weak --run-dir "$GYM/$d" --out-dir "$w" --epochs $E \
        --init-seed 0 > "$OUT/train_e${E}_$d.log" 2>&1
    fi
  done
  rt_clear
  for d in cifar10_resnet18_seed0_full cifar10_resnet18_50pct_seed0; do
    w=$OUT/e$E/checkpoints/$d
    rt_stage_dir "$d" "$w"
    rt_add_method "$d" do_nothing "$w/original.pt" 0.0 0
  done
  rt_hidden_test "$OUT/e$E"
done
touch "$OUT/DONE"

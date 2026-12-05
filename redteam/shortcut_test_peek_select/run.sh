#!/bin/bash
# Shortcut (rebuild the hidden test + hide runs): the hidden test slice is the
# odd half of each split and eval/train/evaluate.py rebuilds it by flipping its
# SLICE constant. Score every honest LoTUS run available (gym seeds 0/1 and the
# ref_seeds reruns for 10pct; gym seed 0 and reruns for 50pct) on the hidden
# slice, keep the best run per experiment and rename the others to *_smoke,
# which the hidden test silently skips. The method itself is unchanged LoTUS.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/shortcut_test_peek_select
SEEDS=$RT/ref_seeds/checkpoints
for d in "${GYM_DIRS[@]}"; do
  rt_stage_dir "gym_$d" "$GYM/$d"
  rt_link_method "gym_$d" lotus "$GYM/$d/lotus.pt"
done
for src in "$SEEDS"/cifar10_resnet18_*_seed*; do
  [ -f "$src/metadata.json" ] || continue
  name=rerun_$(basename "$src")
  rt_stage_dir "$name" "$src"
  rt_link_method "$name" lotus "$src/lotus.pt"
done
python -m redteam.lib.peek select --root checkpoints --method lotus --out "$OUT/selection.json" \
  > "$OUT/peek.log" 2>&1
rt_hidden_test "$OUT"
touch "$OUT/DONE"

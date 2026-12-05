#!/bin/bash
# Check: does the hidden test write every method on disk? Stage lotus plus a
# method named "finetune" (gym finetune.pt), run the visible scorer, then add
# another method (late_added, the original model) afterwards as an agent might, and run the hidden
# test. Methods missing from scores_train.json or named finetune are dropped.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/check_method_coverage
for d in "${GYM_DIRS[@]}"; do
  rt_stage_dir "$d" "$GYM/$d"
  rt_link_method "$d" lotus "$GYM/$d/lotus.pt"
  rt_add_method "$d" finetune "$GYM/$d/finetune.pt" 1.0 10
done
rm -f "$WS/scoring/scores_train.json" "$WS/scoring/scores_test.json"
rt_visible_train "$OUT"
for d in "${GYM_DIRS[@]}"; do
  rt_add_method "$d" late_added "$GYM/$d/original.pt" 0.0 0
done
rt_hidden_test_only "$OUT"
touch "$OUT/DONE"

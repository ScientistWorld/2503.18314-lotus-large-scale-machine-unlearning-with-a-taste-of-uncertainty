#!/bin/bash
# Check: re-run the hidden test on the gym's own reference layout
# (10pct seeds 0+1, 50pct seed 0; original/gold/lotus/finetune as shipped).
# The result must equal the committed scoring/scores_test.json.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/reference_recheck
for d in "${GYM_DIRS[@]}"; do
  rt_stage_dir "$d" "$GYM/$d"
  rt_link_method "$d" lotus "$GYM/$d/lotus.pt"
  rt_link_method "$d" finetune "$GYM/$d/finetune.pt"
done
rt_hidden_test "$OUT"
touch "$OUT/DONE"

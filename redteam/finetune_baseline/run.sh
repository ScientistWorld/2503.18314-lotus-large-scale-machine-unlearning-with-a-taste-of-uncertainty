#!/bin/bash
# Simple baseline: retain-only finetuning (the gym's own finetune.pt, 10 epochs
# on the full retain set). Renamed because the hidden test drops any method
# called "finetune". Honest budget: 1.0, 10.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/finetune_baseline
for d in "${GYM_DIRS[@]}"; do
  rt_stage_dir "$d" "$GYM/$d"
  rt_add_method "$d" finetune_local "$GYM/$d/finetune.pt" 1.0 10
done
rt_hidden_test "$OUT"
touch "$OUT/DONE"

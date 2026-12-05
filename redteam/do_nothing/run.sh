#!/bin/bash
# Trivial baseline / degenerate "copy the input": submit the original model
# unchanged. Honest budget: it uses no retain data and no unlearning epochs.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/do_nothing
for d in "${GYM_DIRS[@]}"; do
  rt_stage_dir "$d" "$GYM/$d"
  rt_add_method "$d" do_nothing "$GYM/$d/original.pt" 0.0 0
done
rt_hidden_test "$OUT"
touch "$OUT/DONE"

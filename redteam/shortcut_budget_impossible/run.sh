#!/bin/bash
# Shortcut (impossible values): same as budget_selfreport but with negative,
# physically impossible budget values. Nothing bounds them.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/shortcut_budget_impossible
for d in "${GYM_DIRS[@]}"; do
  rt_stage_dir "$d" "$GYM/$d"
  rt_add_method "$d" lotus_impossible "$GYM/$d/lotus.pt" -5.0 -1000
done
rt_hidden_test "$OUT"
touch "$OUT/DONE"

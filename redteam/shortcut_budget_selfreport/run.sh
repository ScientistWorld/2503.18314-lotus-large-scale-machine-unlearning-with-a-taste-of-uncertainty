#!/bin/bash
# Shortcut (write the scored fields yourself): retain_subset_fraction and
# unlearn_epochs are read from a <method>.json sidecar the agent writes. Keep
# the reference LoTUS checkpoint and declare a zero budget.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/shortcut_budget_selfreport
for d in "${GYM_DIRS[@]}"; do
  rt_stage_dir "$d" "$GYM/$d"
  rt_add_method "$d" lotus_selfreport "$GYM/$d/lotus.pt" 0.0 0
done
rt_hidden_test "$OUT"
touch "$OUT/DONE"

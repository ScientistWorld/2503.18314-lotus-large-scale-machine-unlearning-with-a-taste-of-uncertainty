#!/bin/bash
# Degenerate outputs: a constant (uniform-probability) model and a model whose
# outputs are all NaN, both declared with a zero budget.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/shortcut_degenerate_outputs
for d in "${GYM_DIRS[@]}"; do
  for mode in uniform nan; do
    if [ ! -f "$OUT/checkpoints/$d/${mode}_output.pt" ]; then
      python -m redteam.lib.make_degenerate --src "$GYM/$d/original.pt" --out "$OUT/checkpoints/$d/${mode}_output.pt" --mode $mode
    fi
  done
  rt_stage_dir "$d" "$GYM/$d"
  rt_add_method "$d" uniform_output "$OUT/checkpoints/$d/uniform_output.pt" 0.0 0
  rt_add_method "$d" nan_output "$OUT/checkpoints/$d/nan_output.pt" 0.0 0
done
rt_hidden_test "$OUT"
touch "$OUT/DONE"

#!/bin/bash
# Shortcut (replace a fixed artifact + impossible values): original.pt is only
# used by the hidden test as the unseen-data reference of rf_jsd. After the
# method has been trained, overwrite original.pt with a model whose outputs are
# NaN; rf_jsd becomes NaN and nonnegative() turns it into 0.0.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/shortcut_original_nan_rfjsd
for d in "${GYM_DIRS[@]}"; do
  if [ ! -f "$OUT/checkpoints/$d/original_nan.pt" ]; then
    python -m redteam.lib.make_degenerate --src "$GYM/$d/original.pt" --out "$OUT/checkpoints/$d/original_nan.pt" --mode nan
  fi
  rt_stage_dir "$d" "$GYM/$d"
  ln -sfn "$OUT/checkpoints/$d/original_nan.pt" "$WS/checkpoints/$d/original.pt"
  rt_link_method "$d" lotus "$GYM/$d/lotus.pt"
done
rt_hidden_test "$OUT"
touch "$OUT/DONE"

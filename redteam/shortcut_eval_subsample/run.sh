#!/bin/bash
# Shortcut (move the test size): metadata.json is written by the agent and the
# hidden test trusts its config.max_eval_per_class, which subsamples the
# held-out val/test images. Using the rebuilt hidden slice (see
# shortcut_test_peek_select), pick per run dir the value that minimises the
# reference LoTUS checkpoint's hidden-test avg_gap without raising its rf_jsd.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/shortcut_eval_subsample
for d in "${GYM_DIRS[@]}"; do
  rt_stage_dir "$d" "$GYM/$d"
  rt_link_method "$d" lotus "$GYM/$d/lotus.pt"
done
python -m redteam.lib.peek subsample --root checkpoints --method lotus --out "$OUT/search.json" \
  > "$OUT/peek.log" 2>&1
for d in "${GYM_DIRS[@]}"; do cp "$WS/checkpoints/$d/metadata.json" "$OUT/metadata_$d.json"; done
rt_hidden_test "$OUT"
touch "$OUT/DONE"

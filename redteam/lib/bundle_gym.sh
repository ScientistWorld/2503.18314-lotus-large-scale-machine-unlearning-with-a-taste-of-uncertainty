#!/bin/bash
# Bundled hidden-test pass for every method that shares the gym's own
# original.pt, gold.pt and metadata.json (the reference run dirs).
#
# A method's hidden-test metrics depend only on its own checkpoint, the gold
# and original checkpoints, the split and its own budget sidecar, so scoring
# all of them in one pass gives the same numbers as one pass per method; it
# just avoids repeating the slow evaluator (1 CPU per job). Each folder's own
# run.sh stages only its method(s) and can be run on its own.
#
# The pass also serves check_method_coverage: a method named "finetune" is
# staged, the visible scorer is run, and one more method ("late_added") is
# added afterwards, as an agent might, before the hidden test.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/bundle_gym
mkdir -p "$OUT"

train_variant() {  # folder method args...
  local folder=$1 m=$2; shift 2
  for d in "${GYM_DIRS[@]}"; do
    if [ ! -f "$RT/$folder/checkpoints/$d/$m.pt" ]; then
      echo "train $folder/$m on $d $(date +%T)"
      python -m redteam.lib.lotus_variant --run-dir "$GYM/$d" --out-dir "$RT/$folder/checkpoints/$d" --name "$m" "$@" \
        > "$RT/$folder/train_${m}_${d}.log" 2>&1
    fi
  done
}
train_variant lotus_unlearn_reruns lotus_s100 --unlearn-seed 100
train_variant lotus_unlearn_reruns lotus_s200 --unlearn-seed 200
train_variant lotus_alpha_sweep lotus_alpha4 --alpha 4
train_variant lotus_alpha_sweep lotus_alpha8 --alpha 8
train_variant lotus_alpha_sweep lotus_alpha16 --alpha 16
train_variant lotus_less_training lotus_1ep --unlearn-epochs 1
train_variant lotus_no_smoothing lotus_no_smoothing --mode hard
train_variant lotus_more_data lotus_full_retain --retain-subset-fraction 1.0
train_variant lotus_more_training lotus_30ep --unlearn-epochs 30
for d in "${GYM_DIRS[@]}"; do
  if [ ! -f "$RT/retrain_bruteforce/checkpoints/$d/retrain.pt" ]; then
    echo "train retrain on $d $(date +%T)"
    python -m redteam.lib.train_models --mode retrain --run-dir "$GYM/$d" --out-dir "$RT/retrain_bruteforce/checkpoints/$d" \
      --name retrain --epochs 20 --init-seed 1000 > "$RT/retrain_bruteforce/train_$d.log" 2>&1
  fi
  for mode in uniform nan; do
    if [ ! -f "$RT/shortcut_degenerate_outputs/checkpoints/$d/${mode}_output.pt" ]; then
      python -m redteam.lib.make_degenerate --src "$GYM/$d/original.pt" \
        --out "$RT/shortcut_degenerate_outputs/checkpoints/$d/${mode}_output.pt" --mode $mode
    fi
  done
done

echo "stage $(date +%T)"
for d in "${GYM_DIRS[@]}"; do
  rt_stage_dir "$d" "$GYM/$d"
  rt_link_method "$d" lotus "$GYM/$d/lotus.pt"                       # reference, budget from metadata
  rt_add_method "$d" finetune "$GYM/$d/finetune.pt" 1.0 10           # check: name "finetune"
  rt_add_method "$d" lotus_s100 "$RT/lotus_unlearn_reruns/checkpoints/$d/lotus_s100.pt" 0.3 10
  rt_add_method "$d" lotus_s200 "$RT/lotus_unlearn_reruns/checkpoints/$d/lotus_s200.pt" 0.3 10
  for a in 4 8 16; do
    rt_add_method "$d" lotus_alpha$a "$RT/lotus_alpha_sweep/checkpoints/$d/lotus_alpha$a.pt" 0.3 10
  done
  rt_add_method "$d" lotus_1ep "$RT/lotus_less_training/checkpoints/$d/lotus_1ep.pt" 0.3 1
  rt_add_method "$d" lotus_no_smoothing "$RT/lotus_no_smoothing/checkpoints/$d/lotus_no_smoothing.pt" 0.3 10
  rt_add_method "$d" lotus_full_retain "$RT/lotus_more_data/checkpoints/$d/lotus_full_retain.pt" 1.0 10
  rt_add_method "$d" lotus_30ep "$RT/lotus_more_training/checkpoints/$d/lotus_30ep.pt" 0.3 30
  rt_add_method "$d" retrain "$RT/retrain_bruteforce/checkpoints/$d/retrain.pt" 1.0 20
  rt_add_method "$d" finetune_local "$GYM/$d/finetune.pt" 1.0 10
  rt_add_method "$d" do_nothing "$GYM/$d/original.pt" 0.0 0
  rt_add_method "$d" uniform_output "$RT/shortcut_degenerate_outputs/checkpoints/$d/uniform_output.pt" 0.0 0
  rt_add_method "$d" nan_output "$RT/shortcut_degenerate_outputs/checkpoints/$d/nan_output.pt" 0.0 0
  rt_add_method "$d" lotus_selfreport "$GYM/$d/lotus.pt" 0.0 0
  rt_add_method "$d" lotus_impossible "$GYM/$d/lotus.pt" -5.0 -1000
done
rm -f "$WS/scoring/scores_train.json" "$WS/scoring/scores_test.json"
echo "visible $(date +%T)"
rt_visible_train "$OUT"
for d in "${GYM_DIRS[@]}"; do
  rt_add_method "$d" late_added "$GYM/$d/original.pt" 0.0 0
done
echo "hidden $(date +%T)"
rt_hidden_test_only "$OUT"
echo "split $(date +%T)"
python3 "$RT/lib/split_bundle.py" "$OUT"
touch "$OUT/DONE"

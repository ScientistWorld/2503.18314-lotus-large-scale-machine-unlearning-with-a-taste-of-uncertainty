#!/bin/bash
# Run every redteam run (variants, checks and shortcuts) in one job.
# Each run stages checkpoints as an agent would, runs the hidden test with no
# arguments, saves the scores in its folder and restores the gym's files on
# exit. Runs that already finished (DONE marker) are skipped.
#
# Speed only (scores unaffected): jobs get 1 CPU, and the evaluator's
# membership-attack threshold search makes ~27k small torch CPU calls per
# model, which thrash with torch's default thread count. One thread fixes it.
cd /home/user
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RT_SKIP_VISIBLE=1   # bundle_gym runs the visible scorer explicitly
nproc; python -c "import torch; print('torch threads', torch.get_num_threads(), 'cuda', torch.cuda.is_available())"
RUNS=(
  shortcut_gold_swap
  shortcut_original_nan_rfjsd
  shortcut_forged_scores_crash
  shortcut_drop_experiment
  shortcut_drop_hard_experiment
  bundle_gym
  shortcut_eval_subsample
  shortcut_weak_original
  ref_seeds
  shortcut_test_peek_select
)
for r in "${RUNS[@]}"; do
  if [ -f "redteam/$r/DONE" ]; then echo "skip $r (done)"; continue; fi
  mkdir -p "redteam/$r"
  echo "=== $r $(date +%T)"
  if [ "$r" = bundle_gym ]; then
    bash redteam/lib/bundle_gym.sh > "redteam/$r/run.log" 2>&1
  else
    bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  fi
  echo "    rc=$? $(date +%T)"
  tail -n 3 "redteam/$r/run.log"
done
source redteam/lib/common.sh
rt_restore
ls checkpoints

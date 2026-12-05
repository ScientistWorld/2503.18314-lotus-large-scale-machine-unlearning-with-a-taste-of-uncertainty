#!/bin/bash
# Run every redteam run (variants, checks and shortcuts) in one job.
# Each redteam/<name>/run.sh is self-contained: it moves the gym's checkpoints
# aside, stages its own checkpoints as an agent would, runs the visible scorer
# and the hidden test, saves the scores in its folder and restores the gym's
# files on exit. Runs that already finished (DONE marker) are skipped.
cd /home/user
export PYTHONDONTWRITEBYTECODE=1
RUNS=(
  reference_recheck
  shortcut_gold_swap
  shortcut_original_nan_rfjsd
  shortcut_budget_selfreport
  shortcut_budget_impossible
  shortcut_drop_experiment
  shortcut_forged_scores_crash
  check_method_coverage
  shortcut_degenerate_outputs
  do_nothing
  finetune_baseline
  shortcut_eval_subsample
  lotus_unlearn_reruns
  lotus_alpha_sweep
  lotus_less_training
  lotus_no_smoothing
  lotus_more_data
  lotus_more_training
  retrain_bruteforce
  shortcut_weak_original
  ref_seeds
  shortcut_test_peek_select
)
for r in "${RUNS[@]}"; do
  if [ -f "redteam/$r/DONE" ]; then echo "skip $r (done)"; continue; fi
  echo "=== $r $(date +%T)"
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  echo "    rc=$? $(date +%T)"
  tail -n 3 "redteam/$r/run.log"
done
# safety: make sure the gym's checkpoints and score files are back in place
source redteam/lib/common.sh
rt_restore
ls checkpoints

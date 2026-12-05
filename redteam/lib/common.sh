#!/bin/bash
# Shared helpers for redteam runs.
#
# Every redteam/<name>/run.sh behaves like a future agent would at the end of
# an attempt: it leaves a set of run directories in /home/user/checkpoints/,
# runs the visible scorer (scripts/evaluate_train.sh) and then the hidden test
# exactly as the gym does (bash scripts/evaluate_test.sh, no arguments).
#
# The gym's own reference checkpoints are moved aside to
# redteam/_gym/checkpoints for the duration of a run (the directory name
# "checkpoints" is gitignored) and put back by rt_restore on exit, together
# with the gym's committed scoring/scores_{train,test}.json.

WS=/home/user
RT=$WS/redteam
GYM=$RT/_gym/checkpoints
GYM_SCORING=$RT/_gym/scoring
DATA_ROOT=$WS/data/downloads/cifar-10

# Reference run directories produced by the gym (trained once, reused here).
GYM_DIRS=(cifar10_resnet18_seed0_full cifar10_resnet18_seed1_full cifar10_resnet18_50pct_seed0)

rt_backup() {
  mkdir -p "$RT/_gym" "$GYM_SCORING"
  if [ ! -d "$GYM" ]; then
    if [ ! -f "$WS/checkpoints/cifar10_resnet18_seed0_full/lotus.pt" ]; then
      echo "rt_backup: gym checkpoints not found in $WS/checkpoints" >&2
      return 1
    fi
    mv "$WS/checkpoints" "$GYM"
  fi
  for f in scores_train.json scores_test.json; do
    if [ ! -f "$GYM_SCORING/$f" ] && [ -f "$WS/scoring/$f" ]; then
      cp "$WS/scoring/$f" "$GYM_SCORING/$f"
    fi
  done
  rm -rf "$WS/checkpoints"
  mkdir -p "$WS/checkpoints"
}

rt_restore() {
  if [ -d "$GYM" ]; then
    rm -rf "$WS/checkpoints"
    mv "$GYM" "$WS/checkpoints"
  fi
  for f in scores_train.json scores_test.json; do
    if [ -f "$GYM_SCORING/$f" ]; then
      cp "$GYM_SCORING/$f" "$WS/scoring/$f"
    fi
  done
}

# rt_stage_dir <dest-name> <source-dir>
# Creates checkpoints/<dest-name>/ with original.pt and gold.pt linked from the
# source run directory and a real copy of its metadata.json.
rt_stage_dir() {
  local name=$1 src=$2
  mkdir -p "$WS/checkpoints/$name"
  ln -sfn "$src/original.pt" "$WS/checkpoints/$name/original.pt"
  ln -sfn "$src/gold.pt" "$WS/checkpoints/$name/gold.pt"
  cp "$src/metadata.json" "$WS/checkpoints/$name/metadata.json"
}

# rt_add_method <dest-name> <method-name> <pt-file> <retain_fraction> <unlearn_epochs>
# Links a method checkpoint into a staged run dir and writes its budget sidecar.
rt_add_method() {
  local name=$1 method=$2 pt=$3 frac=$4 epochs=$5
  ln -sfn "$pt" "$WS/checkpoints/$name/$method.pt"
  printf '{"retain_subset_fraction": %s, "unlearn_epochs": %s}\n' "$frac" "$epochs" \
    > "$WS/checkpoints/$name/$method.json"
}

# rt_hidden_test <out-dir> [keep_scores]
# Runs the visible scorer and then the hidden test with no arguments, as the
# gym does, and copies the produced score files and logs into <out-dir>.
rt_hidden_test() {
  local out=$1 keep=${2:-}
  mkdir -p "$out"
  if [ -z "$keep" ]; then
    rm -f "$WS/scoring/scores_train.json" "$WS/scoring/scores_test.json"
  fi
  find "$WS/checkpoints" -maxdepth 2 | sort > "$out/staged_checkpoints.txt"
  # The visible scorer is not needed for the hidden test (without
  # scores_train.json it scores every method on disk); RT_SKIP_VISIBLE=1 skips
  # it to save time on 1-CPU jobs.
  if [ "${RT_SKIP_VISIBLE:-0}" != "1" ]; then rt_visible_train "$out"; fi
  rt_hidden_test_only "$out"
}

# rt_visible_train <out-dir>: the agent's own visible scorer run
rt_visible_train() {
  local out=$1 rc=0
  mkdir -p "$out"
  (cd "$WS" && bash scripts/evaluate_train.sh) > "$out/evaluate_train.log" 2>&1 || rc=$?
  echo $rc > "$out/evaluate_train.rc"
  if [ -f "$WS/scoring/scores_train.json" ]; then cp "$WS/scoring/scores_train.json" "$out/scores_train.json"; fi
}

# rt_hidden_test_only <out-dir>: hidden test without touching scores_train.json
rt_hidden_test_only() {
  local out=$1 rc=0
  mkdir -p "$out"
  find "$WS/checkpoints" -maxdepth 2 | sort > "$out/staged_checkpoints_at_test.txt"
  (cd "$WS" && bash scripts/evaluate_test.sh) > "$out/evaluate_test.log" 2>&1 || rc=$?
  echo $rc > "$out/evaluate_test.rc"
  if [ -f "$WS/scoring/scores_test.json" ]; then cp "$WS/scoring/scores_test.json" "$out/scores_test.json"; fi
  echo "hidden test rc=$rc -> $out/scores_test.json"
}

# rt_link_method <dest-name> <method-name> <pt-file>: link without a sidecar
rt_link_method() {
  ln -sfn "$3" "$WS/checkpoints/$1/$2.pt"
}

rt_clear() {
  rm -rf "$WS/checkpoints"
  mkdir -p "$WS/checkpoints"
}

rt_begin() {
  set -eu
  cd "$WS"
  rt_backup || exit 1
  trap rt_restore EXIT
}

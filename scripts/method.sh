#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

run_dir="checkpoints/cifar10_resnet18_seed0"
data_root="data/downloads/cifar-10"
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  if [ "${args[$i]}" = "--out-dir" ] && [ $((i + 1)) -lt ${#args[@]} ]; then
    run_dir="${args[$((i + 1))]}"
  fi
  if [ "${args[$i]}" = "--data-root" ] && [ $((i + 1)) -lt ${#args[@]} ]; then
    data_root="${args[$((i + 1))]}"
  fi
done

python -m method.lotus "$@"
bash scripts/evaluate.sh --run-dir "$run_dir" --data-root "$data_root"

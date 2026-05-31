#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

name="${1:-finetune}"
if [ "$name" != "finetune" ]; then
  echo "Only the finetune baseline is packaged as a standalone baseline." >&2
  exit 2
fi
if [ "$#" -gt 0 ]; then
  shift
fi

python -m method.lotus --out-dir checkpoints/cifar10_resnet18_seed0 "$@"
bash scripts/evaluate.sh --run-dir checkpoints/cifar10_resnet18_seed0

#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

bash scripts/method.sh \
  --data-root data/downloads/cifar-10 \
  --out-dir checkpoints/cifar10_resnet18_seed0_smoke \
  --seed 0 \
  --batch-size 128 \
  --original-epochs 1 \
  --gold-epochs 1 \
  --unlearn-epochs 1 \
  --max-train-per-class 80 \
  --max-eval-per-class 20

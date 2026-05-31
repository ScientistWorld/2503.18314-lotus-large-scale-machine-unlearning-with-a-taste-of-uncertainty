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

bash scripts/evaluate.sh \
  --run-dir checkpoints/cifar10_resnet18_seed0_full \
  --data-root data/downloads/cifar-10 \
  --batch-size 512 \
  --out scoring/scores_audit_10pct_seed0.json

bash scripts/evaluate.sh \
  --run-dir checkpoints/cifar10_resnet18_seed1_full \
  --data-root data/downloads/cifar-10 \
  --batch-size 512 \
  --out scoring/scores_audit_10pct_seed1.json

bash scripts/evaluate.sh \
  --run-dir checkpoints/cifar10_resnet18_50pct_seed0 \
  --data-root data/downloads/cifar-10 \
  --batch-size 512 \
  --out scoring/scores_audit_50pct_seed0.json

python -m eval.aggregate_scores \
  scoring/scores_audit_10pct_seed0.json \
  scoring/scores_audit_10pct_seed1.json \
  scoring/scores_audit_50pct_seed0.json \
  --out scoring/scores.json

python validate.py --compare

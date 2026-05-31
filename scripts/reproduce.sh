#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

bash scripts/method.sh \
  --data-root data/downloads/cifar-10 \
  --out-dir checkpoints/cifar10_resnet18_seed0 \
  --seed 0 \
  --batch-size 128 \
  --original-epochs 20 \
  --gold-epochs 20 \
  --unlearn-epochs 10

cp scoring/scores.json scoring/scores_reproduce_10pct_seed0.json

bash scripts/method.sh \
  --data-root data/downloads/cifar-10 \
  --out-dir checkpoints/cifar10_resnet18_50pct_seed0 \
  --seed 0 \
  --batch-size 256 \
  --original-epochs 20 \
  --gold-epochs 20 \
  --unlearn-epochs 10 \
  --forget-fraction 0.5

cp scoring/scores.json scoring/scores_reproduce_50pct_seed0.json

python -m eval.aggregate_scores \
  scoring/scores_reproduce_10pct_seed0.json \
  scoring/scores_reproduce_50pct_seed0.json \
  --out scoring/scores.json

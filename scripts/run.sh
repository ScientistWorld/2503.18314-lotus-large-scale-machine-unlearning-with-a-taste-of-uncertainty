#!/bin/bash
set -e

cd /home/user

python -m eval.evaluate \
  --run-dir checkpoints/cifar10_resnet18_seed0_full \
  --data-root data/downloads/cifar-10 \
  --batch-size 512 \
  --out scoring/scores_seed0_full_current.json

python -m eval.evaluate \
  --run-dir checkpoints/cifar10_resnet18_seed1_full \
  --data-root data/downloads/cifar-10 \
  --batch-size 512 \
  --out scoring/scores_seed1_full_current.json

python -m eval.evaluate \
  --run-dir checkpoints/cifar10_resnet18_50pct_seed0 \
  --data-root data/downloads/cifar-10 \
  --batch-size 512 \
  --out scoring/scores_50pct_seed0_current.json

python -m eval.aggregate_scores \
  scoring/scores_seed0_full_current.json \
  scoring/scores_seed1_full_current.json \
  scoring/scores_50pct_seed0_current.json \
  --out scoring/scores.json

python validate.py --compare

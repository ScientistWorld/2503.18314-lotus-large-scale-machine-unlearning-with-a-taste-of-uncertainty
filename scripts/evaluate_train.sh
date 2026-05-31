#!/bin/bash
# Visible train-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh: it reads method checkpoint artifacts and writes
# a score JSON using the experiments/metrics from scoring/reference.json.

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py --out scoring/scores_train.json "$@"

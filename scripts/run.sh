#!/bin/bash
set -e

cd /home/user

bash scripts/evaluate_train.sh \
  --checkpoints-root checkpoints \
  --data-root data/downloads/cifar-10 \
  --batch-size 512

bash scripts/evaluate_test.sh \
  --checkpoints-root checkpoints \
  --data-root data/downloads/cifar-10 \
  --batch-size 512

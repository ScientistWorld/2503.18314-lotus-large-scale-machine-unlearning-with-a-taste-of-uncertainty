#!/bin/bash
# Reproduce the reference end to end: (re)build any missing gym asset, run
# LoTUS and the finetuning baseline on every instance, and score them on the
# dev and hidden instances.
set -e
cd /home/user
bash scripts/build_gym.sh
python -m method.lotus --method-name lotus --seed 0
python -m baseline.finetune --method-name finetune --retain full
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh

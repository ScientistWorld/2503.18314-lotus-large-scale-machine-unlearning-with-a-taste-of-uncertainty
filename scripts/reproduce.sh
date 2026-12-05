#!/bin/bash
# Reproduce the reference end to end: (re)build any missing gym asset, select
# alpha as the paper does, run LoTUS and the finetuning baseline on every instance, and score them on the
# dev and hidden instances.
set -e
cd /home/user
bash scripts/build_gym.sh
python -m method.tune_alpha          # paper's alpha search on the dev instances
python -m method.lotus --method-name lotus --seed 0   # alpha from method/alpha_selected.json
python -m baseline.finetune --method-name finetune --retain full
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh

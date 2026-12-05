#!/bin/bash
# Run the paper's finetuning baseline on every unlearning instance and
# evaluate on the dev instances. Extra arguments go to baseline/finetune.py.
#   bash scripts/baseline.sh [--method-name finetune] [--retain full|allowed]
set -e
cd /home/user
python -m baseline.finetune "$@"
bash scripts/evaluate.sh

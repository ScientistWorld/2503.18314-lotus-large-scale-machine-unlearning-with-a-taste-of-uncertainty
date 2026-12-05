#!/bin/bash
# Run the paper's method (LoTUS) on every unlearning instance and evaluate on
# the dev instances. Extra arguments go to method/lotus.py.
#   bash scripts/method.sh [--method-name lotus] [--alpha 2] ...
set -e
cd /home/user
python -m method.lotus "$@"
bash scripts/evaluate.sh

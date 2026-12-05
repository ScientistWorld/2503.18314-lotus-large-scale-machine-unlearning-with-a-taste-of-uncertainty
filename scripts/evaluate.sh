#!/bin/bash
# Standard evaluation for development: scores every method directory under
# checkpoints/ on the visible dev instances (same evaluator as
# scripts/evaluate_train.sh) and writes scoring/scores.json.
#
# A method is evaluated by writing one ResNet18 state_dict per instance to
# checkpoints/<method>/<instance>.pt (see data/instances.py); no other output
# of the method is read.
set -e
cd /home/user
mkdir -p scoring
rm -f scoring/scores.json
python -m eval.train.evaluate --out scoring/scores.json

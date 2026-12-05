#!/bin/bash
# Development evaluation. Runs with no arguments and scores every method
# directory under checkpoints/ (checkpoints/<method>/<instance>.pt) on the
# visible dev instances; writes scoring/scores_train.json.
set -e
cd /home/user
mkdir -p scoring
rm -f scoring/scores_train.json
python -m eval.train.evaluate --out scoring/scores_train.json

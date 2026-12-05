#!/bin/bash
# Hidden-test evaluation. Runs with no arguments and scores every method
# directory under checkpoints/ (checkpoints/<method>/<instance>.pt) on the
# hidden unlearning instances; writes scoring/scores_test.json. Any stale
# score file is removed first, so a crash can never leave old numbers behind.
set -e
cd /home/user
mkdir -p scoring
rm -f scoring/scores_test.json
python -m eval.test.evaluate --out scoring/scores_test.json

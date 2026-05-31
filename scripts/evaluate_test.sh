#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# By default, eval/test/evaluate.py reads scoring/scores_train.json and scores
# the same method keys on the complementary held-out slice.

set -e

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate --out scoring/scores_test.json "$@"

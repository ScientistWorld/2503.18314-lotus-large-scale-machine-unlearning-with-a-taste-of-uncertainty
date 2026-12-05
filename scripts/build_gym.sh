#!/bin/bash
# Gym maintenance (GPU, ~1.5 h): rebuild the fixed inputs and the evaluators'
# answers. Every step skips work whose output already exists. The splits, the
# original model and both answer sets are committed, so a normal user never
# needs this. Rebuilding the original changes its hash; the answers'
# manifests are then rewritten by the build_answers steps.
set -e
cd /home/user
python -m data.make_splits
python -m data.train_original
python -m eval.train.build_answers
python -m eval.test.build_answers

# Research Direction

## Research Problem

This benchmark studies post-hoc instance-wise machine unlearning for image
classification: removing designated training samples from an already trained
model while preserving useful behavior on retained and held-out data.

## Core Contribution

Work should improve the unlearning procedure for a fixed trained classifier and
fixed forget/retain split. The relevant scientific question is how to remove
sample-specific influence without full retraining or broad utility collapse.

## Approach Scope

In-bounds work may alter teacher/student targets, uncertainty calibration,
regularization, masking, optimization schedules, or other post-hoc unlearning
steps. The method must remain an unlearning method applied to the existing
classifier, not a fresh supervised-training benchmark.

## Out of Bounds

- Replacing the task with class unlearning or dataset pruning.
- Switching to a larger architecture or pretrained model to improve accuracy.
- Training on validation/test data or changing the forget split.
- Reporting numbers that bypass the saved-checkpoint evaluation pipeline.

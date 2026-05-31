# Experiment Overview

## cifar10_resnet18_instance_10pct

This experiment tests the central machine-unlearning goal on a small public
vision benchmark: remove a stratified 10% subset of training instances from a
trained classifier while preserving utility on retained and held-out data. It
compares the submitted checkpoint to a retain-only gold model using both
accuracy-gap and distributional metrics. Local finetuning diagnostics are
documented in `PROGRESS.md`, but are excluded from the official score contract
because they do not reproduce the paper's exact baseline row.

The committed `scoring/scores.json` aggregates the completed visible and
held-out score slices so every declared public metric is present. The individual
full-run outputs are retained as `scoring/scores_seed0.json` and
`scoring/scores_seed1.json`.

## cifar10_resnet18_instance_50pct

This experiment increases the requested deletion volume to a stratified 50% of
the CIFAR-10 training set. It checks whether the unlearning system still
approximates the retain-only gold model when the retain pool is much smaller
and the forget set is no longer a small perturbation.

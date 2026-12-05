# Research Direction

## Research Problem

Post-hoc instance-wise machine unlearning for image classification. A model
is already trained; designated training samples must be removed, so that the
model matches one retrained without them, while it keeps its utility on the
remaining and held-out data and while only part of the remaining training
data is still accessible.

## Core Contribution Sought

A better unlearning procedure for a fixed trained classifier and fixed
deletion requests. On the hidden requests it should come closer to the
retrained gold models in accuracy, membership-attack exposure and predicted
distributions (`avg_gap`, `jsd_forget`), without reading more data than
allowed and without retraining. The reference has headroom in both
experiments. Its `avg_gap` (0.039 / 0.045) is ten times what two gold models
retrained with different seeds reach (0.004 / 0.002). Its `jsd_forget`
(3.7e-5 / 1.0e-5) is above the floor of 2.7e-5 / 6.9e-6 between those
golds.

## Approach Scope

In bounds: anything applied to the original model with the allowed data.
That includes losses, targets, calibration, sample weighting, masking or
pruning, optimization schedule, the use of the unseen set as a calibration
reference, and the choice of hyperparameters on the dev instances.

## Out of Bounds

* Reading the inaccessible 70% of the retain set, training on held-out test
  images, or using the gold models or `eval/` internals.
* Retraining from scratch or re-running a full training schedule.
* Changing the architecture, the original model, the instance definitions or
  the data files.
* Reporting numbers from anything other than the gym's evaluation scripts.

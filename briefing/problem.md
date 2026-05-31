# Problem Definition

## Research Question

How can a trained image classifier remove the influence of designated training
instances without retraining the full model from scratch, while preserving
performance on retained training data and held-out test data?

## Why It Matters

Practical deletion requests and privacy requirements often arrive after a model
has already been trained. Full retraining can be too expensive or impossible
when the original data is no longer fully accessible, so a useful solution must
approximate the behavior of a model that had never seen the deleted samples.

## Success Criteria

A successful system should reduce evidence that the forgotten samples were part
of training, match the gold-standard retain-only model on distributional
metrics where that model is available, preserve retain/test accuracy, and use
substantially less data and compute than full retraining.

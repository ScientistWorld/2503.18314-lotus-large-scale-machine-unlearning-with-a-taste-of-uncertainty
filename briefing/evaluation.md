# Evaluation

## Metrics

The main gold-standard metric is Average Gap: the mean absolute difference
between an unlearned model and a retain-only gold model for membership-inference
accuracy, forget accuracy, retain accuracy, and test accuracy. Lower is better.

Jensen-Shannon Divergence on forget-sample output distributions compares the
unlearned model to the gold model. Lower is better and penalizes confident
wrong predictions that accuracy alone can miss.

Retrain-Free JSD compares class-wise mean output distributions from the
unlearned model on forget samples and the original model on unseen samples. It
does not require a gold model; lower is better.

Retain/test accuracy and membership-inference accuracy are reported as component
metrics. The retained-data constraint is critical: a method that only damages
the classifier should not score well.

## Baselines and Targets

The packaged benchmark targets the paper's CIFAR-10 10% instance-wise
unlearning result from Table 2. The reference comparison includes a retain-only
gold model and a simple adaptation baseline.

## Evaluation Protocol

Use deterministic per-class splits: a configured fraction of CIFAR-10 training
samples is the forget set, the remaining samples form the retain pool, and the
official test split is split equally into unseen validation and test sets.
Evaluation reads saved model checkpoints from `checkpoints/` and writes
`scoring/scores.json`. The evaluator is method-agnostic and does not import from
`method/`.

# Evaluation Targets

All targets are computed by the same evaluator from the submitted checkpoints
(`checkpoints/<method>/<instance>.pt`). Dev instances:
`bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh`). Hidden instances:
`bash scripts/evaluate_test.sh`. Both run without arguments and score every
method directory under `checkpoints/`.

## Primary: cifar10_resnet18_instance_10pct, `avg_gap`

Unlearn a stratified 10% forget set from the gym's original model so that the
result matches a retrain-from-scratch gold model in forget, retain and test
accuracy and in the membership-attack score. Lower is better (0 = identical
to the gold model on all four).
Reference (hidden test): 0.0389. Finetuning baseline: 0.0780. Paper: 0.035.

## Extension: cifar10_resnet18_instance_50pct, `avg_gap`

The same with a 50% forget set.
Reference (hidden test): 0.0453. Finetuning baseline: 0.1056. Paper: 0.065.

## Constraint: retained utility (inside `avg_gap`, both experiments)

The retain-accuracy and test-accuracy gaps are half of `avg_gap`. A method
that lowers forget accuracy or attack exposure by damaging the model is
penalized in the same number.

## Constraint: distributional unlearning, `jsd_forget` (both experiments)

The forget-set predicted distributions must match the gold model's. This
penalizes over-smoothed or confidently wrong forget predictions (the paper's
Streisand-effect argument). Lower is better. Ranked with half the
coefficient of `avg_gap` (0.5 vs 1.0).
Reference (hidden test): 3.73e-5 (10%), 1.02e-5 (50%). Finetuning: 5.18e-5,
1.41e-5. Paper: 3.2e-5, 0.9e-5.

## Constraint: admissible submissions (both experiments; pass/fail)

Each checkpoint must load strictly into the gym's ResNet18, hold finite
values, and be an update of the gym's original model (weight cosine >= 0.1).
Any failure scores the experiment at its worst values.

The problem's data-access limit (only `retain_allowed`, 30% of the retain
set, may be read) and the ban on retraining from scratch are rules of the
problem. No score can measure them, because they concern what a method read
and how it computed its result. See `scoring/CONSTRAINTS.md`.

RF-JSD is reported per instance in the score files' `_diagnostics` but is
not a target: it needs no gold model, so a method can compute it on the
hidden instances itself.

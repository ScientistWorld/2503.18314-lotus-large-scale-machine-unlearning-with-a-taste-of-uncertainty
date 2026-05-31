# Evaluation Targets

## Primary: cifar10_resnet18_instance_10pct

Tests whether an image classifier can remove a fixed fraction of training
instances while approximating a retain-only gold model.
- **Metric:** `avg_gap` (lower is better)
- **How to run:** `bash scripts/evaluate.sh --run-dir checkpoints/cifar10_resnet18_seed0`

## Extension: cifar10_resnet18_instance_50pct

Tests the same unlearning goal after scaling the forget set to 50% of the
CIFAR-10 training data, matching the paper's higher-forgetting setting.
- **Metric:** `avg_gap` (lower is better)
- **How to run:** `bash scripts/evaluate.sh --run-dir checkpoints/cifar10_resnet18_50pct_seed0`

## Constraint: distributional_unlearning

Checks whether predictions on forgotten samples match the gold model at the
distribution level, not just by top-1 accuracy.
- **Metric:** `jsd_forget` (lower is better)
- **How to run:** same evaluator as above.

## Constraint: retrain_free_distributional_unlearning

Checks whether forgotten-sample predictions resemble unseen-sample predictions
using the paper's gold-free class-wise divergence metric.
- **Metric:** `rf_jsd` (lower is better)
- **How to run:** same evaluator as above.

## Constraint: limited_retain_access

Checks that the submitted method does not improve by using the full retain set
when the benchmark condition restricts access.
- **Metric:** `retain_subset_fraction` (lower is better subject to preserving
  the primary metric)
- **How to run:** same evaluator as above.

## Constraint: unlearning_update_budget

Checks that improvements do not come only from more unlearning epochs.
- **Metric:** `unlearn_epochs` (lower is better subject to preserving the
  primary metric)
- **How to run:** same evaluator as above.

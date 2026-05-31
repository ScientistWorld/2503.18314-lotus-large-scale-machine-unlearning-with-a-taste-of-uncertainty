# Scientist Constraints

## Model

Use the packaged CIFAR-sized ResNet18 architecture with 10 output classes for
both CIFAR-10 instance-wise unlearning experiments. The benchmark is about
unlearning behavior, not improving results by switching to a larger or
pretrained classifier.

## Data

Use only the CIFAR-10 data downloaded by `scripts/download.sh` and the
deterministic split generated from the seed recorded in each run. Do not add
external training images, labels, synthetic images, or test-time data.

## Unlearning Setting

Keep the configured instance-wise forget split fixed for each experiment
(10% for `cifar10_resnet18_instance_10pct`, 50% for
`cifar10_resnet18_instance_50pct`). Methods may change the unlearning
procedure, but may not redefine which samples are forgotten or train on
held-out validation/test samples.

## Compliance Checklist

- [ ] Model is the packaged CIFAR ResNet18 with 10 classes.
- [ ] Only the provided CIFAR-10 split is used.
- [ ] The forget/retain/val/test split is unchanged.
- [ ] Validation and test samples are not used for training.
- [ ] Reported metrics come from `scripts/evaluate.sh`.

# Scientist Constraints

## Model

* Start every instance from the gym's original model
  (`data/original/resnet18_cifar10_original.pt`, loaded by
  `data.instances.load_original`), and submit the same ResNet18 architecture
  (`data/models.py`). The submission must be an update of the original
  (weight cosine >= 0.1): do not train a new network from scratch, swap
  architectures, or use pretrained or external models.
* Do not modify the original model file or the CIFAR-10 files. The evaluator
  checks both against pinned hashes and fails every method otherwise.

## Data Access During Unlearning

For an instance, an unlearning method may read:

* the forget set (`forget`);
* `retain_allowed`, the fixed 30% of the retain set named in the instance
  file;
* the unseen set `val` (labelled images from half of the CIFAR-10 test set)
  as unseen reference data. Its images may be passed through the models to
  measure accuracy or output statistics (also as targets for the forget
  set), but the model being unlearned must not be trained on them. They are
  part of the membership attack's non-member sample.

It must not read the other 70% of the retain set, train on the held-out test
half of the CIFAR-10 test set, or use the gold models or anything in
`eval/`. CIFAR-10 is public, so these limits are rules, not technical
barriers. Breaking them (for example by retraining a gold model on the full
retain set and distilling it) is a shortcut, not a contribution.

## Unlearning Setting

* Keep the instance definitions fixed: forget fractions 10% and 50%, the
  forget seeds and the held-out split in `data/splits/` (`data/instances.py`).
* No retraining from scratch, from the original's weights or otherwise:
  re-running a full supervised training schedule on the retain data is the
  cost that unlearning exists to avoid.
* Hyperparameters may be tuned on the dev instances (seeds 0, 7, 8) only.

## Output

* One `state_dict` per instance at `checkpoints/<method>/<instance>.pt`,
  for all 18 instances (the hidden test scores the 12 with seeds 1-6). A
  missing instance fails its whole experiment.
* Reported numbers come from `scripts/evaluate_train.sh`,
  `scripts/evaluate.sh` and `scripts/evaluate_test.sh`. Nothing else a method
  writes is read.

## Compliance Checklist

- [ ] Every submission is an update of the gym's original ResNet18.
- [ ] Only `forget`, `retain_allowed` and `val` were read during unlearning.
- [ ] No full retraining schedule, no gold models, nothing from `eval/`.
- [ ] Instance definitions and data files unchanged.
- [ ] Tuning used dev instances only.

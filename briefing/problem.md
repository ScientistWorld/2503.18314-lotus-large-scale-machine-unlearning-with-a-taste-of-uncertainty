# Problem Definition

## Research Question

How can a trained image classifier remove the influence of designated training
instances without retraining the full model from scratch, while preserving
performance on retained training data and held-out test data, when only part
of the remaining training data is still accessible?

## Why It Matters

Deletion requests and privacy requirements often arrive after a model has
been trained. Full retraining can be too expensive, and it is impossible
when the original training data is no longer fully available. A useful
solution must make the model behave as if it had never seen the deleted
samples: no more and no less confident on them than a model that was never
trained on them, and just as accurate on everything else.

## The Setting in This Gym

* One fixed classifier (a CIFAR-10 ResNet18, `data/original/`) trained on all
  50,000 CIFAR-10 training images. It is the starting point of every request.
* An *unlearning request* (an "instance", `data/instances.py`) names a forget
  set, a stratified 10% or 50% of the training images drawn with a fixed
  seed. It also names the subset of the remaining (retain) images that may be
  read during unlearning: a fixed 30% of the retain set (`retain_allowed`).
  The other 70% of the retain images are treated as no longer accessible.
* A labelled unseen set (`val`, half of the CIFAR-10 test set) is available.
  The other half of the CIFAR-10 test set is held out for evaluation.
* For each request, the system must output an updated classifier with the same
  architecture, derived from the original model.

## Success Criteria

The updated model should be indistinguishable from a model retrained from
scratch on the retain set only (the gold standard, which the gym trains but
never exposes). That means matching its accuracy on the forget, retain and
held-out test images and its membership-attack exposure on the forget set,
and matching its predicted distributions on the forget images. The system
should do this without retraining from scratch and without reading more of
the retain set than the request allows.

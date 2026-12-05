# Evaluation

## What a Method Submits

One ResNet18 `state_dict` per unlearning instance:

    checkpoints/<method_name>/<instance_name>.pt

There are two experiments: 10% and 50% forget sets. Each has 3 visible dev
instances (forget seeds 0, 7, 8), scored by `scripts/evaluate_train.sh` /
`scripts/evaluate.sh`, and 6 hidden instances (seeds 1-6), scored by the
hidden test (`scripts/evaluate_test.sh`). The forget sets of all instances are
public in `data/splits/`, because a method needs them as input. The gold
models and the held-out test images are not inputs. Only the checkpoints are
read: no number, flag or sidecar file written by a method is used.

## Metrics (per instance, then averaged over the experiment's instances)

The gold standard is a ResNet18 retrained from scratch on the instance's
retain set with the same recipe as the original model.

* **`avg_gap`** (scored, lower is better): the mean of the absolute
  differences from the gold model in four quantities:
  * forget-set accuracy;
  * retain-set accuracy (all retain images, including those a method may not
    read);
  * held-out test accuracy;
  * membership-attack score on the forget set: the fraction of forget images
    that a class-balanced logistic regression on prediction entropy, fit with
    retain images as members and unseen images as non-members, calls members.

  Matching the gold model on forget accuracy and attack score measures
  forgetting. Matching it on retain and test accuracy measures retained
  utility. A model that is simply damaged scores badly.
* **`jsd_forget`** (scored, lower is better): Jensen-Shannon divergence
  between the submitted and the gold model's predicted class distributions on
  the forget images (the paper code's whole-matrix `JSDiv`, so values are
  small: about 1e-5). It catches over-smoothed or confidently wrong forget
  predictions that accuracy misses.
* `rf_jsd` (reported in `_diagnostics`, not scored): JSD between the
  class-wise mean predictions of the submitted model on the forget set and of
  the original model on held-out images. It needs no gold model, so a method
  could optimise it directly.
* The diagnostics also list each instance's component accuracies, the
  attack score and `weight_cosine` (see below).

## Ranking

Each experiment's scored metrics enter the rank with the weights and
coefficients in `scoring/reference.json`: experiment weights 0.6 (10%) and
0.4 (50%), and coefficient magnitudes 1.0 for `avg_gap` (the main metric,
which also carries retained utility) and 0.5 for `jsd_forget` (a supplementary
check on the forget set only). Each metric's improvement over the reference
counts after division by its spread across attempts.

For scale: two gold models retrained with different seeds differ by avg_gap
0.004 (10%) / 0.002 (50%) and jsd_forget 2.7e-5 / 6.9e-6. Those values are
the practical floor of the two metrics.

## Validity Checks (a failure scores the experiment at its worst value)

* Every instance of the experiment needs a checkpoint that loads strictly into
  the gym's ResNet18 and contains only finite values.
* The submission must be an update of the gym's original model: the
  parameter-weighted mean cosine similarity of its conv/linear weights to the
  original's must be at least 0.1. Models trained from a fresh
  initialization sit near 0.
* The metrics must be finite and within their possible ranges.
* The evaluator checks the CIFAR-10 files and the original model against
  pinned hashes. If either was modified, every method fails.

A failed experiment gets `avg_gap = 1` and the largest possible `jsd_forget`,
so a missing or broken submission always ranks below a working one.

## Baselines

* `lotus`, the reference: the reproduced paper method, run once on every instance.
* `finetune`: retain-set finetuning of the original model (paper Table 5
  settings). It reads the full retain set, as the paper's baseline does, so
  it gets more data than the problem allows.
* Doing nothing (submitting the original model) scores about the same as
  finetuning on both experiments.

`scoring/scores_test.json` holds the hidden-test numbers of the reference and
the baseline. `scoring/reference.json` holds the paper's own numbers.

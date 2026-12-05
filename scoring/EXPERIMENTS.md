# Experiment Overview

Both experiments start from the same trained CIFAR-10 classifier. They ask
for its updated version after a deletion request, and they score how closely
it matches a model retrained from scratch without the deleted images. Each is
scored as the mean over 6 hidden deletion requests (different forget sets,
each with its own retrained reference model). 3 further requests per
experiment are visible for development.

## cifar10_resnet18_instance_10pct (weight 0.6)

The central unlearning goal on a standard vision benchmark: remove a
stratified 10% of the training images. The updated model must behave on them
like a model that never saw them, in accuracy, in membership-attack exposure
and in its predicted distributions. It must keep the retrained model's
accuracy on the remaining training images and on held-out test images. Only
30% of the remaining training images may be read while unlearning. This is
the paper's main instance-wise setting (its Table 2).

## cifar10_resnet18_instance_50pct (weight 0.4)

The same goal with half of the training set deleted. The retrained reference
model is then trained on half as much data. It is noticeably less accurate
and less confident than the original, so the gap that unlearning must close
is larger. The forget set is also no longer a small perturbation of the
training data. This checks that a method scales with the deletion volume
(the paper's Table 3).

## What Each Scored Number Establishes

* `avg_gap`: the balance of forgetting (matching the retrained model's forget
  accuracy and attack exposure) and retention (matching its retain and test
  accuracy). Retention is the constraint side: a method that forgets by
  damaging the model loses here.
* `jsd_forget`: whether the forget-set predictions match the retrained model as
  distributions, not just in top-1 accuracy. Over-smoothing and confidently
  wrong answers both cost.

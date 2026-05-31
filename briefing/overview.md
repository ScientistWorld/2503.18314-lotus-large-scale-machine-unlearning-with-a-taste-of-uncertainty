# Overview

- **Paper ID:** 2503.18314
- **Title:** LoTUS: Large-Scale Machine Unlearning with a Taste of Uncertainty
- **Domain:** Computer Vision / Machine Unlearning
- **TL;DR:** LoTUS removes instance-level training influence by dynamically
  smoothing teacher outputs for forgotten samples while preserving retained
  behavior through distillation.

## Short Summary

The paper studies post-hoc machine unlearning for image classifiers. It proposes
an output-space method that increases prediction uncertainty on forget samples
up to a bound estimated from unseen data, rather than blindly damaging the
model. The paper evaluates CIFAR-10/100, TinyImageNet, MUFAC, and ImageNet1k,
and introduces RF-JSD for settings where a retrained gold model is unavailable.

## Key Results

- On CIFAR-10 with ResNet18 and a 10% forget set, LoTUS reports lower Average
  Gap than finetuning and other baselines.
- LoTUS uses only 30% of the retain pool during unlearning in the main
  instance-wise setting.
- RF-JSD is reported to correlate strongly with gold-standard JSD while avoiding
  full retraining.

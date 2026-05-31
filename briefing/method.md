# Paper's Method

## Key Contribution

LoTUS performs machine unlearning directly in output space. It treats excessive
confidence on training samples as a sign of sample-specific memorization and
calibrates uncertainty so forgotten samples resemble unseen data while retained
samples remain close to the original model.

## Approach

The method uses a frozen teacher and trainable student, both initialized from
the original classifier. At each unlearning epoch it computes
`tau = exp(alpha * (Acc(student, forget) - Acc(original, unseen)))`. Forget
samples receive Gumbel-softmax teacher targets with this dynamic temperature.
Retain samples receive near-hard Gumbel-softmax teacher targets. The student is
trained with soft-label cross entropy against these mixed targets.

The reproduction implements the ResNet18 CIFAR-10 instance-wise setting with
AdamW unlearning, weight decay `5e-4`, `alpha=2`, a 10% forget split, and 30%
of the retain pool used during LoTUS unlearning.

## Main Claims

The primary claim is that output-space uncertainty calibration can approximate
gold-standard unlearning while preserving retained utility and using much less
data than full retraining. Secondary claims are that RF-JSD provides a useful
gold-free evaluation signal and that the method is efficient on larger models
and datasets.

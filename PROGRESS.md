# Progress

## What Works

The workspace now contains a LoTUS reproduction implementation for CIFAR-10
ResNet18 instance-wise unlearning. The method code trains an original model, a
retain-only gold model, runs LoTUS with dynamic Gumbel-softmax distillation, and
also writes a finetuning baseline checkpoint.

The evaluator is separate from `method/`: it loads saved checkpoints, rebuilds
the same data splits from `data/`, computes Average Gap components, JSD,
RF-JSD, and writes `scoring/scores.json`.

On continuation audit, `python validate.py` passes. No completed job artifacts
or scores are present yet.

The audit identified one fidelity issue: LoTUS unlearning batches were using
non-augmented CIFAR samples. This has been fixed so the forget and retain
unlearning batches use the same train-time augmentation family as the
original/gold training loaders, while metrics still evaluate on deterministic
non-augmented splits.

## Results

No compute job has completed yet. The next submitted job is a small smoke test
with reduced samples and one epoch per stage, intended to establish
`method_runs`.

## Remaining

Run the smoke test, fix any container or runtime issues, then submit a full
CIFAR-10 ResNet18 run with the paper's 10 unlearning epochs. After that,
compare LoTUS against finetuning and decide whether more seeds are needed for
`core_claim`.

## Issues

The login node lacks the Python ML stack, so validation requiring PyTorch must
run in the scheduled container. CIFAR-10 is available in `shared/datasets` and
symlinked into `data/downloads` for this machine; `scripts/download.sh` contains
the verified portable fetch for fresh clones.

## Deviations from Paper

The first submitted job is a smoke test with smaller data and fewer epochs; it
is only for execution validation and does not support a milestone above
`method_runs`. The full reproduction target remains CIFAR-10 ResNet18 with a
10% forget split, 30% retain subset for LoTUS, and 10 unlearning epochs.

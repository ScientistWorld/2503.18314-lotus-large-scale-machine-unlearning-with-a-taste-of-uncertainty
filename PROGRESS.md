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

Smoke job `c3ee6b20-77f` completed successfully. It trained original, gold,
LoTUS, and finetuning checkpoints on 800 CIFAR-10 training samples and wrote
`scoring/scores.json`. The run stayed near chance accuracy (`0.10` forget,
retain, and test accuracy for gold/original), so it only establishes
`method_runs`, not the core claim.

After the smoke run, the evaluator was tightened so `scoring/scores.json`
contains only metrics declared in `scoring/reference.json` and does not score
wall-clock timings or the original pre-unlearning model. `python validate.py
--compare` passes on the smoke scores.

## Remaining

Run the full CIFAR-10 ResNet18 seed-0 experiment with 20 original epochs,
20 gold epochs, and the paper's 10 LoTUS unlearning epochs. After that,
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

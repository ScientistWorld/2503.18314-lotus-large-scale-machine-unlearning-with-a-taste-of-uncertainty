# Progress

## What Works

The workspace now contains a LoTUS reproduction implementation for CIFAR-10
ResNet18 instance-wise unlearning. The method code trains an original model, a
retain-only gold model, runs LoTUS with dynamic Gumbel-softmax distillation, and
also writes a local finetuning sanity-baseline checkpoint.

The evaluator is separate from `method/`: it loads saved checkpoints, rebuilds
the same data splits from `data/`, computes Average Gap components, JSD,
RF-JSD, and writes `scoring/scores.json`.

On continuation audit, `python validate.py` passes.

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

Full CIFAR-10 seed-0 job `a08e6f10-916` completed successfully. It used the
standard 50k CIFAR-10 training set, a 10% instance forget split, ResNet18,
20 original epochs, 20 retain-only gold epochs, and 10 unlearning epochs.
`python validate.py --compare` passes on the produced scores.

| method | Avg Gap | forget JSD | retain fraction | unlearn epochs |
| --- | ---: | ---: | ---: | ---: |
| gold retrain | 0.0000 | 0.0000 | 1.00 | 0 |
| local finetune | 0.0353 | 0.0454 | 1.00 | 10 |
| LoTUS | 0.0203 | 0.0398 | 0.30 | 10 |

This supports the core claim on the primary metric: LoTUS is closer to the
gold retrained model than the local finetuning sanity baseline while using
only the paper's 30% retain subset during unlearning. A copy of the seed-0
score artifact is stored in
`scoring/scores_seed0.json`.

Full CIFAR-10 seed-1 job `8c00b6cb-dad` also completed successfully:

| method | Avg Gap | forget JSD | retain fraction | unlearn epochs |
| --- | ---: | ---: | ---: | ---: |
| gold retrain | 0.0000 | 0.0000 | 1.00 | 0 |
| local finetune | 0.0208 | 0.0323 | 1.00 | 10 |
| LoTUS | 0.0160 | 0.0317 | 0.30 | 10 |

The local finetuning rows above are diagnostic only. They are not included in
the official `scoring/scores.json`, because their metric profile does not match
the paper's finetuning baseline closely enough to use the same reference key.
The final `scoring/scores.json` is the mean over seed 0 and seed 1 for the
paper-comparable gold and LoTUS rows:

| method | Avg Gap | forget JSD | retain fraction | unlearn epochs |
| --- | ---: | ---: | ---: | ---: |
| gold retrain | 0.0000 | 0.0000 | 1.00 | 0 |
| LoTUS | 0.0181 | 0.0357 | 0.30 | 10 |

The added CIFAR-10 ResNet18 50% forget-set run completed successfully:

| method | Avg Gap | forget JSD | retain fraction | unlearn epochs |
| --- | ---: | ---: | ---: | ---: |
| gold retrain | 0.0000 | 0.0000 | 1.00 | 0 |
| LoTUS | 0.0547 | 0.0652 | 0.30 | 10 |

This extends the reproduction beyond the minimum setting and supports
`core_claim_plus`: LoTUS remains close to the gold retrained model when the
forget set is scaled to 50% of CIFAR-10, matching the paper's additional
forget-volume axis.

## Remaining

Reproducing secondary claims would require additional axes not yet implemented,
such as CIFAR-100/TinyImageNet, ViT backbones, synthetic CIFAKE unseen data, or
the RF-JSD correlation study across all baselines.

## Issues

The login node lacks the Python ML stack, so validation requiring PyTorch must
run in the scheduled container. CIFAR-10 is available in `shared/datasets` and
symlinked into `data/downloads` for this machine; `scripts/download.sh` contains
the verified portable fetch for fresh clones.

The two-seed Average Gap result is numerically plausible and favorable compared
with the paper's LoTUS Table 2 value (`0.035`). The raw forget-set JSD is not:
the evaluator implements the paper's samplewise JSD definition, but the
reproduced two-seed mean LoTUS JSD (`0.0357`) and local finetuning JSD
(`0.0389`) are far above the paper's raw Table 2 values (`0.000032` and
`0.000103`). The ordering still matches the paper, but the absolute scale
remains an open residual mismatch, likely tied to independently trained
original/gold checkpoints and reduced training schedule rather than a shortcut
in the method.

The packaged finetuning checkpoint is intentionally scored as
`finetune_local`, not `finetune`, because its Average Gap is much lower than
the paper's Table 2 finetuning row. That makes it useful as an internal sanity
baseline without incorrectly claiming to reproduce the authors' exact baseline
hyperparameter recipe.

## Deviations from Paper

The first submitted job is a smoke test with smaller data and fewer epochs; it
is only for execution validation and does not support a milestone above
`method_runs`.

The two full runs use the paper's CIFAR-10 ResNet18 10% forget setting and
10 LoTUS unlearning epochs, but train original and gold checkpoints for 20
epochs rather than exactly matching the authors' full training recipe. This is
the main documented scale deviation for the current reproduction.

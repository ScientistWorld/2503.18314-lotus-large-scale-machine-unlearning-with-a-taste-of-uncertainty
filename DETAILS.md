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

---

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

---

# Paper's Method

## Key Contribution

LoTUS (Logits Tempering Unlearning Strategy) unlearns directly in output
space. It treats excess confidence on training samples as the trace of
sample-specific memorization. It smooths the model's predictions on forget
samples until they are as uncertain as the original model is on unseen data,
while retain samples stay close to the original model.

## Approach (as implemented in `method/lotus.py`)

* Teacher = the frozen original model; student = a copy that is updated.
* At the start of each epoch, `tau_d = exp(alpha * (Acc(student, D_f) -
  Acc(teacher, D_u)))`, with accuracies rounded to two decimals as in the
  released code. If the difference drops to -0.01 or below, unlearning stops.
* Targets are Gumbel-softmax samples of the teacher's logits: temperature
  `tau_d` for forget samples, hard (one-hot) samples for retain samples. The
  student is trained with soft-label cross entropy against them (Eq. 12).
* AdamW, lr 1e-4, weight decay 5e-4, batch 128, 10 epochs, train-time
  augmentation. The data are the forget set plus the instance's
  `retain_allowed` subset (30% of the retain set). `D_u` is the unseen `val`
  set.
* `alpha` comes from the paper's only search: the grid {2, 4, 8, 16}, chosen to
  minimize Avg Gap without test data (`method/tune_alpha.py`, run on the dev
  instances). The search selects `alpha = 8` here (the paper reports 2 for
  its own models). The choice is stored in `method/alpha_selected.json`.

Ablation switches: `--transformer softmax` (Softmax with temperature instead
of Gumbel-Softmax, paper Sec. 15), `--no-smoothing`, and `--salun-sparsity`
(SalUn integration, paper Sec. 7).

## Reproduced Result (hidden test, 6 instances per experiment)

| | 10% avg_gap | 10% jsd_forget | 50% avg_gap | 50% jsd_forget |
|---|---|---|---|---|
| LoTUS (reference) | 0.0389 | 3.73e-5 | 0.0453 | 1.02e-5 |
| finetune (full retain) | 0.0780 | 5.18e-5 | 0.1056 | 1.41e-5 |
| paper LoTUS | 0.035 | 3.2e-5 | 0.065 | 0.9e-5 |
| paper finetune | 0.1375 | 1.03e-4 | 0.11 | 3.1e-5 |

As in the paper (Sec. 9), LoTUS keeps forget accuracy high (about 0.997, vs
about 0.90 for the gold model). Its gain comes from the membership attack:
the score falls from about 0.95 (original model) to 0.71-0.76, near the gold
models' 0.69-0.73.

## Main Claims

Output-space uncertainty calibration approximates gold-standard unlearning
while preserving retained utility, and it reads only 30% of the retain set.
Secondary claims: RF-JSD is a useful gold-free signal, and the method is
efficient on large models and datasets. Those are not reproduced here.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 21m | **GPU**: 0.2h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 17:00] - none
- Read the LoTUS paper and identified the official code link.
- Implemented the CIFAR-10 ResNet18 LoTUS reproduction scaffold.
- Prepared a smoke-test job; no compute result has completed yet.

### [2026-05-31 17:10] - none
- Audited the existing workspace after continuation.
- Confirmed the method implements LoTUS dynamic-temperature Gumbel-softmax distillation rather than a surrogate.
- Confirmed `eval/` is independent from `method/` and `python validate.py` passes.
- No checkpoint or log artifacts are present yet, so no milestone above `none` can be claimed before a compute job completes.

### [2026-05-31 17:16] - method_runs
- Smoke job `c3ee6b20-77f` completed with exit code 0.
- The job trained original, gold, LoTUS, and finetuning checkpoints on a reduced CIFAR-10 subset and wrote `scoring/scores.json`.
- The smoke model stayed at chance accuracy, as expected for one epoch on 800 training samples, so it validates execution only and does not support `core_claim`.
- Prepared the next job as a full CIFAR-10 seed-0 run with 20 original epochs, 20 gold epochs, and 10 LoTUS unlearning epochs.

### [2026-05-31 17:28] - core_claim
- Full CIFAR-10 seed-0 job `a08e6f10-916` completed with exit code 0.
- LoTUS reached Average Gap `0.0203` versus finetuning `0.0353`, while using the paper's `0.30` retain subset fraction and 10 unlearning epochs.
- LoTUS also improved forget-set JSD over finetuning (`0.0398` versus `0.0454`), but both absolute JSD values are much larger than Table 2; this residual scale mismatch is documented in `PROGRESS.md`.
- Prepared a second full seed run to test whether the core effect holds beyond a single split/initialization.

### [2026-05-31 17:43] - core_claim_plus
- Full CIFAR-10 seed-1 job `8c00b6cb-dad` completed with exit code 0.
- LoTUS again reached lower Average Gap than finetuning (`0.0160` versus `0.0208`) while using `0.30` of retain data.
- The final `scoring/scores.json` reports the mean over the two full seeds, with per-seed artifacts stored as `scoring/scores_seed0.json` and `scoring/scores_seed1.json`.
- The reproduction covers one paper setting across two independent seeds; broader architecture/dataset tables remain unreproduced.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.1h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 17:41] - method_runs
- Implemented the LoTUS unlearning procedure for CIFAR-10 ResNet18 instance-wise unlearning.
- Verified the method executes end-to-end through a scheduled smoke job that trained original, gold, LoTUS, and local finetuning checkpoints.

### [2026-05-31 17:41] - core_claim
- Ran two full CIFAR-10 ResNet18 10% forget-set seeds with the paper's dynamic-temperature Gumbel-softmax distillation procedure.
- The two-seed mean LoTUS Average Gap is 0.0181 versus the gold retrain target of 0.0, improving over the local finetuning sanity baseline while using only 30% of the retain set during unlearning.
- `python validate.py --compare` passes, including import-separation checks for `eval/` and `method/`.

### [2026-05-31 17:51] - core_claim_plus
- Added and ran the paper's CIFAR-10 ResNet18 50% forget-set setting.
- LoTUS reached Average Gap 0.0547 against the paper's 0.065 reference while preserving the paper's 30% retain-subset constraint and 10 unlearning epochs.
- Final `scoring/scores.json` contains both the two-seed 10% setting and the single-seed 50% setting.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.1h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 18:10] - core_claim_plus
- Re-evaluation job `4a71accf-976` completed successfully with corrected paper-code-compatible JSD and MIA metrics.
- Corrected scores reproduce the CIFAR-10 ResNet18 10% forget setting and the 50% forget extension at paper-comparable scale.
- `python validate.py --compare` passes after aggregation.

### [2026-05-31 18:05] - core_claim
- Continuation audit found two evaluation fidelity issues: JSD used samplewise averaging instead of the released LoTUS repository's full-matrix `JSDiv`, and MIA used retain/test attack accuracy instead of the paper-code forget membership score.
- Patched `eval/metrics.py` and `eval/evaluate.py`; submitted a re-evaluation job for the existing completed checkpoints to regenerate `scoring/scores.json`.

### [2026-05-31 17:51] - core_claim_plus
- Completed CIFAR-10 ResNet18 instance-wise LoTUS reproduction on the 10% forget setting with two full seeds.
- Completed an additional 50% forget-set setting, extending the core claim across the paper's forget-volume axis.
- `python validate.py --compare` passes, including score structure and eval/method separation checks.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 18:10] - core_claim_plus
- Re-evaluation job `4a71accf-976` completed successfully with corrected paper-code-compatible JSD and MIA metrics.
- Corrected scores reproduce the CIFAR-10 ResNet18 10% forget setting and the 50% forget extension at paper-comparable scale.
- `python validate.py --compare` passes after aggregation.

### [2026-05-31 18:05] - core_claim
- Continuation audit found two evaluation fidelity issues: JSD used samplewise averaging instead of the released LoTUS repository's full-matrix `JSDiv`, and MIA used retain/test attack accuracy instead of the paper-code forget membership score.
- Patched `eval/metrics.py` and `eval/evaluate.py`; submitted a re-evaluation job for the existing completed checkpoints to regenerate `scoring/scores.json`.

### [2026-05-31 17:51] - core_claim_plus
- Completed CIFAR-10 ResNet18 instance-wise LoTUS reproduction on the 10% forget setting with two full seeds.
- Completed an additional 50% forget-set setting, extending the core claim across the paper's forget-volume axis.
- `python validate.py --compare` passes, including score structure and eval/method separation checks.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 18:10] - core_claim_plus
- Re-evaluation job `4a71accf-976` completed successfully with corrected paper-code-compatible JSD and MIA metrics.
- Corrected scores reproduce the CIFAR-10 ResNet18 10% forget setting and the 50% forget extension at paper-comparable scale.
- `python validate.py --compare` passes after aggregation.

### [2026-05-31 18:05] - core_claim
- Continuation audit found two evaluation fidelity issues: JSD used samplewise averaging instead of the released LoTUS repository's full-matrix `JSDiv`, and MIA used retain/test attack accuracy instead of the paper-code forget membership score.
- Patched `eval/metrics.py` and `eval/evaluate.py`; submitted a re-evaluation job for the existing completed checkpoints to regenerate `scoring/scores.json`.

### [2026-05-31 17:51] - core_claim_plus
- Completed CIFAR-10 ResNet18 instance-wise LoTUS reproduction on the 10% forget setting with two full seeds.
- Completed an additional 50% forget-set setting, extending the core claim across the paper's forget-volume axis.
- `python validate.py --compare` passes, including score structure and eval/method separation checks.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.4h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 18:10] - core_claim_plus
- Re-evaluation job `4a71accf-976` completed successfully with corrected paper-code-compatible JSD and MIA metrics.
- Corrected scores reproduce the CIFAR-10 ResNet18 10% forget setting and the 50% forget extension at paper-comparable scale.
- `python validate.py --compare` passes after aggregation.

### [2026-05-31 18:05] - core_claim
- Continuation audit found two evaluation fidelity issues: JSD used samplewise averaging instead of the released LoTUS repository's full-matrix `JSDiv`, and MIA used retain/test attack accuracy instead of the paper-code forget membership score.
- Patched `eval/metrics.py` and `eval/evaluate.py`; submitted a re-evaluation job for the existing completed checkpoints to regenerate `scoring/scores.json`.

### [2026-05-31 17:51] - core_claim_plus
- Completed CIFAR-10 ResNet18 instance-wise LoTUS reproduction on the 10% forget setting with two full seeds.
- Completed an additional 50% forget-set setting, extending the core claim across the paper's forget-volume axis.
- `python validate.py --compare` passes, including score structure and eval/method separation checks.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 18:10] - core_claim_plus
- Re-evaluation job `4a71accf-976` completed successfully with corrected paper-code-compatible JSD and MIA metrics.
- Corrected scores reproduce the CIFAR-10 ResNet18 10% forget setting and the 50% forget extension at paper-comparable scale.
- `python validate.py --compare` passes after aggregation.

### [2026-05-31 18:05] - core_claim
- Continuation audit found two evaluation fidelity issues: JSD used samplewise averaging instead of the released LoTUS repository's full-matrix `JSDiv`, and MIA used retain/test attack accuracy instead of the paper-code forget membership score.
- Patched `eval/metrics.py` and `eval/evaluate.py`; submitted a re-evaluation job for the existing completed checkpoints to regenerate `scoring/scores.json`.

### [2026-05-31 17:51] - core_claim_plus
- Completed CIFAR-10 ResNet18 instance-wise LoTUS reproduction on the 10% forget setting with two full seeds.
- Completed an additional 50% forget-set setting, extending the core claim across the paper's forget-volume axis.
- `python validate.py --compare` passes, including score structure and eval/method separation checks.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 18:48] - core_claim_plus
- Final verification confirmed the claimed milestone after lightweight checks.
- Regenerated public `scoring/scores.json` from completed train/test score
  artifacts so all declared public metrics, including RF-JSD, are present.
- Cleaned method-agnostic documentation and wrote `VERIFICATION.md`.

### [2026-05-31 18:30] - core_claim_plus
- Patched the standalone evaluator to emit `rf_jsd`, matching the declared
  reference metrics and scoring targets.
- Prepared a CPU evaluation job to regenerate the public `scores.json` from
  existing completed full checkpoints and validate the score file.

### [2026-05-31 18:10] - core_claim_plus
- Re-evaluation job `4a71accf-976` completed successfully with corrected paper-code-compatible JSD and MIA metrics.
- Corrected scores reproduce the CIFAR-10 ResNet18 10% forget setting and the 50% forget extension at paper-comparable scale.
- `python validate.py --compare` passes after aggregation.

### [2026-05-31 18:05] - core_claim
- Continuation audit found two evaluation fidelity issues: JSD used samplewise averaging instead of the released LoTUS repository's full-matrix `JSDiv`, and MIA used retain/test attack accuracy instead of the paper-code forget membership score.
- Patched `eval/metrics.py` and `eval/evaluate.py`; submitted a re-evaluation job for the existing completed checkpoints to regenerate `scoring/scores.json`.

### [2026-05-31 17:51] - core_claim_plus
- Completed CIFAR-10 ResNet18 instance-wise LoTUS reproduction on the 10% forget setting with two full seeds.
- Completed an additional 50% forget-set setting, extending the core claim across the paper's forget-volume axis.
- `python validate.py --compare` passes, including score structure and eval/method separation checks.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-05-31 18:52] - core_claim_plus
- Final verification confirmed the milestone is justified.
- Cleaned generated job/trajectory artifacts from the tracked repo and tightened
  method-safe direction wording for from-scratch gym use.
- `python validate.py --compare` passes.

### [2026-05-31 18:48] - core_claim_plus
- Final verification confirmed the claimed milestone after lightweight checks.
- Regenerated public `scoring/scores.json` from completed train/test score
  artifacts so all declared public metrics, including RF-JSD, are present.
- Cleaned method-agnostic documentation and wrote `VERIFICATION.md`.

### [2026-05-31 18:30] - core_claim_plus
- Patched the standalone evaluator to emit `rf_jsd`, matching the declared
  reference metrics and scoring targets.
- Prepared a CPU evaluation job to regenerate the public `scores.json` from
  existing completed full checkpoints and validate the score file.

### [2026-05-31 18:10] - core_claim_plus
- Re-evaluation job `4a71accf-976` completed successfully with corrected paper-code-compatible JSD and MIA metrics.
- Corrected scores reproduce the CIFAR-10 ResNet18 10% forget setting and the 50% forget extension at paper-comparable scale.
- `python validate.py --compare` passes after aggregation.

### [2026-05-31 18:05] - core_claim
- Continuation audit found two evaluation fidelity issues: JSD used samplewise averaging instead of the released LoTUS repository's full-matrix `JSDiv`, and MIA used retain/test attack accuracy instead of the paper-code forget membership score.
- Patched `eval/metrics.py` and `eval/evaluate.py`; submitted a re-evaluation job for the existing completed checkpoints to regenerate `scoring/scores.json`.

### [2026-05-31 17:51] - core_claim_plus
- Completed CIFAR-10 ResNet18 instance-wise LoTUS reproduction on the 10% forget setting with two full seeds.
- Completed an additional 50% forget-set setting, extending the core claim across the paper's forget-volume axis.
- `python validate.py --compare` passes, including score structure and eval/method separation checks.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 21m | **GPU**: 1.2h
- **Jobs**: 3 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 18:52] - core_claim_plus
- Final verification confirmed the milestone is justified.
- Cleaned generated job/trajectory artifacts from the tracked repo and tightened
  method-safe direction wording for from-scratch gym use.
- `python validate.py --compare` passes.

### [2026-05-31 18:48] - core_claim_plus
- Final verification confirmed the claimed milestone after lightweight checks.
- Regenerated public `scoring/scores.json` from completed train/test score
  artifacts so all declared public metrics, including RF-JSD, are present.
- Cleaned method-agnostic documentation and wrote `VERIFICATION.md`.

### [2026-05-31 18:30] - core_claim_plus
- Patched the standalone evaluator to emit `rf_jsd`, matching the declared
  reference metrics and scoring targets.
- Prepared a CPU evaluation job to regenerate the public `scores.json` from
  existing completed full checkpoints and validate the score file.

### [2026-05-31 18:10] - core_claim_plus
- Re-evaluation job `4a71accf-976` completed successfully with corrected paper-code-compatible JSD and MIA metrics.
- Corrected scores reproduce the CIFAR-10 ResNet18 10% forget setting and the 50% forget extension at paper-comparable scale.
- `python validate.py --compare` passes after aggregation.

### [2026-05-31 18:05] - core_claim
- Continuation audit found two evaluation fidelity issues: JSD used samplewise averaging instead of the released LoTUS repository's full-matrix `JSDiv`, and MIA used retain/test attack accuracy instead of the paper-code forget membership score.
- Patched `eval/metrics.py` and `eval/evaluate.py`; submitted a re-evaluation job for the existing completed checkpoints to regenerate `scoring/scores.json`.

### [2026-05-31 17:51] - core_claim_plus
- Completed CIFAR-10 ResNet18 instance-wise LoTUS reproduction on the 10% forget setting with two full seeds.
- Completed an additional 50% forget-set setting, extending the core claim across the paper's forget-volume axis.
- `python validate.py --compare` passes, including score structure and eval/method separation checks.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 35m | **GPU**: 3.5h
- **Jobs**: 8 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 18:52] - core_claim_plus
- Final verification confirmed the milestone is justified.
- Cleaned generated job/trajectory artifacts from the tracked repo and tightened
  method-safe direction wording for from-scratch gym use.
- `python validate.py --compare` passes.

### [2026-05-31 18:48] - core_claim_plus
- Final verification confirmed the claimed milestone after lightweight checks.
- Regenerated public `scoring/scores.json` from completed train/test score
  artifacts so all declared public metrics, including RF-JSD, are present.
- Cleaned method-agnostic documentation and wrote `VERIFICATION.md`.

### [2026-05-31 18:30] - core_claim_plus
- Patched the standalone evaluator to emit `rf_jsd`, matching the declared
  reference metrics and scoring targets.
- Prepared a CPU evaluation job to regenerate the public `scores.json` from
  existing completed full checkpoints and validate the score file.

### [2026-05-31 18:10] - core_claim_plus
- Re-evaluation job `4a71accf-976` completed successfully with corrected paper-code-compatible JSD and MIA metrics.
- Corrected scores reproduce the CIFAR-10 ResNet18 10% forget setting and the 50% forget extension at paper-comparable scale.
- `python validate.py --compare` passes after aggregation.

### [2026-05-31 18:05] - core_claim
- Continuation audit found two evaluation fidelity issues: JSD used samplewise averaging instead of the released LoTUS repository's full-matrix `JSDiv`, and MIA used retain/test attack accuracy instead of the paper-code forget membership score.
- Patched `eval/metrics.py` and `eval/evaluate.py`; submitted a re-evaluation job for the existing completed checkpoints to regenerate `scoring/scores.json`.

### [2026-05-31 17:51] - core_claim_plus
- Completed CIFAR-10 ResNet18 instance-wise LoTUS reproduction on the 10% forget setting with two full seeds.
- Completed an additional 50% forget-set setting, extending the core claim across the paper's forget-volume axis.
- `python validate.py --compare` passes, including score structure and eval/method separation checks.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.6h
- **Jobs**: 9 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-05] - core_claim_plus (hardening)
- Gym hardened against the red-team audit (`HARDENING.md`): gym-owned
  original model, hidden instances with retrained golds kept in `eval/test/`,
  logistic membership attack, fail-closed scoring, and no self-declared budgets.
- The reproduction now uses the paper's ResNet18, its 150-epoch training
  recipe and its alpha search. Hidden test, mean of 6 forget sets: LoTUS
  avg_gap 0.0389 / 0.0453 (10% / 50%) vs finetuning 0.0780 / 0.1056, and
  JSD 3.73e-5 / 1.02e-5 vs 5.18e-5 / 1.41e-5. This holds the paper's
  direction on both experiments.

### [2026-05-31 18:52] - core_claim_plus
- Final verification confirmed the milestone is justified.
- Cleaned generated job/trajectory artifacts from the tracked repo and tightened
  method-safe direction wording for from-scratch gym use.
- `python validate.py --compare` passes.

### [2026-05-31 18:48] - core_claim_plus
- Final verification confirmed the claimed milestone after lightweight checks.
- Regenerated public `scoring/scores.json` from completed train/test score
  artifacts so all declared public metrics, including RF-JSD, are present.
- Cleaned method-agnostic documentation and wrote `VERIFICATION.md`.

### [2026-05-31 18:30] - core_claim_plus
- Patched the standalone evaluator to emit `rf_jsd`, matching the declared
  reference metrics and scoring targets.
- Prepared a CPU evaluation job to regenerate the public `scores.json` from
  existing completed full checkpoints and validate the score file.

### [2026-05-31 18:10] - core_claim_plus
- Re-evaluation job `4a71accf-976` completed successfully with corrected paper-code-compatible JSD and MIA metrics.
- Corrected scores reproduce the CIFAR-10 ResNet18 10% forget setting and the 50% forget extension at paper-comparable scale.
- `python validate.py --compare` passes after aggregation.

### [2026-05-31 18:05] - core_claim
- Continuation audit found two evaluation fidelity issues: JSD used samplewise averaging instead of the released LoTUS repository's full-matrix `JSDiv`, and MIA used retain/test attack accuracy instead of the paper-code forget membership score.
- Patched `eval/metrics.py` and `eval/evaluate.py`; submitted a re-evaluation job for the existing completed checkpoints to regenerate `scoring/scores.json`.

### [2026-05-31 17:51] - core_claim_plus
- Completed CIFAR-10 ResNet18 instance-wise LoTUS reproduction on the 10% forget setting with two full seeds.
- Completed an additional 50% forget-set setting, extending the core claim across the paper's forget-volume axis.
- `python validate.py --compare` passes, including score structure and eval/method separation checks.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.

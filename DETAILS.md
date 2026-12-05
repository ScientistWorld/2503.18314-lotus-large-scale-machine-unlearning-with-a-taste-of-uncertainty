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
performance on retained training data and held-out test data?

## Why It Matters

Practical deletion requests and privacy requirements often arrive after a model
has already been trained. Full retraining can be too expensive or impossible
when the original data is no longer fully accessible, so a useful solution must
approximate the behavior of a model that had never seen the deleted samples.

## Success Criteria

A successful system should reduce evidence that the forgotten samples were part
of training, match the gold-standard retain-only model on distributional
metrics where that model is available, preserve retain/test accuracy, and use
substantially less data and compute than full retraining.

---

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

---

# Evaluation

## Metrics

The main gold-standard metric is Average Gap: the mean absolute difference
between an unlearned model and a retain-only gold model for membership-inference
accuracy, forget accuracy, retain accuracy, and test accuracy. Lower is better.

Jensen-Shannon Divergence on forget-sample output distributions compares the
unlearned model to the gold model. Lower is better and penalizes confident
wrong predictions that accuracy alone can miss.

Retrain-Free JSD compares class-wise mean output distributions from the
unlearned model on forget samples and the original model on unseen samples. It
does not require a gold model; lower is better.

Retain/test accuracy and membership-inference accuracy are reported as component
metrics. The retained-data constraint is critical: a method that only damages
the classifier should not score well.

## Baselines and Targets

The packaged benchmark targets the paper's CIFAR-10 10% instance-wise
unlearning result from Table 2. The reference comparison includes a retain-only
gold model and a simple adaptation baseline.

## Evaluation Protocol

Use deterministic per-class splits: a configured fraction of CIFAR-10 training
samples is the forget set, the remaining samples form the retain pool, and the
official test split is split equally into unseen validation and test sets.
Evaluation reads saved model checkpoints from `checkpoints/` and writes
`scoring/scores.json`. The evaluator is method-agnostic and does not import from
`method/`.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.

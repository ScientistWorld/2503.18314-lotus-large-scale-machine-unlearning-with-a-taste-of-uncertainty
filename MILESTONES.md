# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.

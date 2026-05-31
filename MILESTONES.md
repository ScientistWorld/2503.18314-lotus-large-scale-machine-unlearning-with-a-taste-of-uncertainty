# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 18:05] - core_claim
- Continuation audit found two evaluation fidelity issues: JSD used samplewise averaging instead of the released LoTUS repository's full-matrix `JSDiv`, and MIA used retain/test attack accuracy instead of the paper-code forget membership score.
- Patched `eval/metrics.py` and `eval/evaluate.py`; submitted a re-evaluation job for the existing completed checkpoints to regenerate `scoring/scores.json`.

### [2026-05-31 17:51] - core_claim_plus
- Completed CIFAR-10 ResNet18 instance-wise LoTUS reproduction on the 10% forget setting with two full seeds.
- Completed an additional 50% forget-set setting, extending the core claim across the paper's forget-volume axis.
- `python validate.py --compare` passes, including score structure and eval/method separation checks.

## Stop Justification
- Completed at milestone `core_claim_plus`.

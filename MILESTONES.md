# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.

# Reproduction Milestones

**Current: method_runs**

## Progress Log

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

## Stop Justification

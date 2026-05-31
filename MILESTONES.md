# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-05-31 17:28] - core_claim
- Full CIFAR-10 seed-0 job `a08e6f10-916` completed with exit code 0.
- LoTUS reached Average Gap `0.0203` versus the local finetuning sanity baseline `0.0353`, while using the paper's `0.30` retain subset fraction and 10 unlearning epochs.
- LoTUS also improved forget-set JSD over the local finetuning sanity baseline (`0.0398` versus `0.0454`), but both absolute JSD values are much larger than Table 2; this residual scale mismatch is documented in `PROGRESS.md`.
- Prepared a second full seed run to test whether the core effect holds beyond a single split/initialization.

### [2026-05-31 17:43] - core_claim_plus
- Full CIFAR-10 seed-1 job `8c00b6cb-dad` completed with exit code 0.
- LoTUS again reached lower Average Gap than the local finetuning sanity baseline (`0.0160` versus `0.0208`) while using `0.30` of retain data.
- The final `scoring/scores.json` reports the mean over the two full seeds, with per-seed artifacts stored as `scoring/scores_seed0.json` and `scoring/scores_seed1.json`.
- The reproduction covers one paper setting across two independent seeds; broader architecture/dataset tables remain unreproduced.

## Stop Justification
- Completed at milestone `core_claim_plus`.

> **Historical (May 2026).** Describes an earlier version of this gym. The
> current design and its audit are in `HARDENING.md`; the problem and the
> measurement are in `briefing/` and `scoring/`.

# Train/Test Evaluation Design Notes

## Checks performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked that both split evaluators discover method checkpoints from run directories instead of using a hardcoded method default.
- Checked for train/test cross-imports with grep. No `eval/train` import from `eval/test`, and no `eval/test` import from `eval/train`.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran static syntax checks with `bash -n` on both split scripts and parsed `scoring/reference.json` as JSON.

## Changes made

- Added `rf_jsd` to the metric keys emitted by both `eval/train/evaluate.py` and `eval/test/evaluate.py`.
- Added `rf_jsd` to both experiments in `scoring/reference.json` with a nonzero penalty coefficient. This sharpens the split because a method that only matches the retain-only gold checkpoint on visible samples can still be caught by the gold-free class-wise forget-vs-unseen distribution signal.
- Added required `description` fields for every metric in `scoring/reference.json`.

## Runtime/design concerns for the runner iteration

- The split evaluators still re-run inference from checkpoints on CIFAR-10 rather than slicing precomputed prediction artifacts. This is lightweight relative to training, but the runner should confirm it is acceptable for repeated improve-mode evaluations.
- `method_budget` has a special fallback for the current `lotus` artifact name when no sidecar metadata exists. Future methods remain supported through sidecar JSON or `metadata["methods"]`, but the runner should verify new methods write budget metadata if they use non-default retain access or epoch counts.
- `rf_jsd` can be very close to zero and may show tiny negative values if the repository-compatible JSD implementation returns numerical noise. Treat near-zero values as numerical floor behavior, not a meaningful improvement below zero.

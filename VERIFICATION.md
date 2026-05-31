# Verification Report

## Initial Assessment

The workspace claimed `core_claim_plus` and contained completed CIFAR-10
instance-wise unlearning results for 10% and 50% forget splits. The method,
evaluation, environment, and train/test score artifacts were present. The claim
was broadly justified, but the public `scoring/scores.json` lagged behind the
train/test evaluators and did not include every declared scored metric.

## Issues Found

- **Minor:** `scoring/scores.json` was stale relative to
  `scoring/reference.json`; it omitted `rf_jsd`, even though RF-JSD had a
  nonzero coefficient and was present in `scores_train.json` and
  `scores_test.json`.
- **Minor:** Strictly method-agnostic documentation had small leaks or stale
  wording, including naming the architecture in `scoring/EXPERIMENTS.md` and
  describing the comparison in `briefing/evaluation.md` in method-specific
  terms.
- **Minor:** `scoring/CONSTRAINTS.md` described only the 10% forget split even
  though `scores.json` also includes the 50% forget experiment.
- **Cosmetic:** `PROGRESS.md` did not list RF-JSD in the final public result
  tables.

## Fixes Applied

- Regenerated `scoring/scores.json` from the completed train/test score
  artifacts using `python -m eval.aggregate_scores`, so both public experiments
  include `avg_gap`, `jsd_forget`, `rf_jsd`, `retain_subset_fraction`, and
  `unlearn_epochs`.
- Cleaned method-agnostic documentation in `briefing/evaluation.md` and
  `scoring/EXPERIMENTS.md`.
- Added notes to `scoring/reference.json` explaining that RF-JSD is a scored
  gym constraint metric while the paper reports per-method RF-JSD only for a
  larger-scale setting.
- Updated `scoring/CONSTRAINTS.md` and `PROGRESS.md` to match the actual score
  contract.
- Verified the CIFAR-10 URL in `scripts/download.sh` returns HTTP 200.

Validation run:

- `python validate.py --compare` passed.
- `bash -n scripts/*.sh` passed.
- `python -m py_compile eval/evaluate.py eval/aggregate_scores.py eval/train/evaluate.py eval/test/evaluate.py validate.py` passed.

## Final Judgment

The workspace is ready to serve as a gym. The evaluation is separated from the
method implementation, reads saved artifacts, includes benefit and constraint
metrics, and covers both the minimum setting and an additional forget-volume
setting. From-scratch agents can use the problem/evaluation/data files without
seeing the paper's method, while improve-mode agents have a working LoTUS
implementation and documented reproduction results.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: reproduction covers CIFAR-10 ResNet18 settings only; broader
  datasets/backbones and secondary analyses remain unreproduced.

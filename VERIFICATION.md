> **Historical (May 2026).** Describes an earlier version of this gym. The
> current design and its audit are in `HARDENING.md`; the problem and the
> measurement are in `briefing/` and `scoring/`.

# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`. That milestone is justified: it
contains a faithful LoTUS implementation, completed CIFAR-10 ResNet18
instance-wise unlearning runs for 10% and 50% forget splits, public scores,
train/test score slices, and reusable scripts.

The main gym contract was already sound. I focused this pass on final
cleanliness, method-agnostic documentation, scoring incentives, and portability.

## Issues Found

- **Minor:** Generated scheduler job logs were tracked under `jobs/`, and raw
  trajectory JSONL files were still tracked. These are run artifacts and should
  not ship as benchmark source.
- **Minor:** `scoring/DIRECTION.md` included wording about one specific
  target-design family. It was not a code leak, but it was more specific than
  from-scratch mode needs.

No critical issues were found. Scoring does not use wall-clock speed, the
nonzero coefficients measure scientific quantities rather than reproduction
error, and method-agnostic files no longer expose the paper algorithm.

## Fixes Applied

- Added `jobs/` to `.gitignore`.
- Removed tracked `jobs/` and `trajectory/` artifacts from the repository.
- Tightened `scoring/DIRECTION.md` so it describes the allowed research scope
  without suggesting a particular method family.
- Added a final `core_claim_plus` verification entry to `MILESTONES.md`.

Validation checks:

- `curl -I -L --max-time 15 https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`
  returned HTTP 200.
- `python validate.py --compare` passed.
- `bash -n scripts/*.sh` passed.
- `python -m py_compile eval/evaluate.py eval/aggregate_scores.py eval/train/evaluate.py eval/test/evaluate.py validate.py data/cifar.py method/lotus.py method/models.py` passed.
- Score metric coverage matches `scoring/reference.json` for all methods in
  `scoring/scores.json`.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents have the
paper method and documented reproduction results. From-scratch agents can use
the problem, data, scoring, and evaluation files without needing or seeing the
method implementation. The evaluation reads saved artifacts, keeps `eval/`
independent from `method/`, includes benefit and constraint metrics, and has
visible/held-out score slices with matching method keys.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: reproduction covers CIFAR-10 ResNet18 instance-wise settings;
  broader datasets, ViT runs, and secondary RF-JSD correlation studies remain
  unreproduced.

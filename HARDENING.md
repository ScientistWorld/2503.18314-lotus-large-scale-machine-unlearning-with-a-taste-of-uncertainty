# Hardening report (iteration 11)

Gym: LoTUS, CIFAR-10 / ResNet18 instance-wise unlearning. Experiments:
`cifar10_resnet18_instance_10pct` (weight 0.6) and `..._50pct` (weight 0.4).
Scored metrics: `avg_gap` (coefficient 1.0) and `jsd_forget` (0.5), both
lower is better. There is no `REVIEW.md`, so this report answers `REDTEAM.md`
only.

All "after" numbers are hidden-test numbers from `eval/test/evaluate.py`.
They come from the final job (`redteam/hardening/audit_extra.sh`; results in
`redteam/hardening/results/`, rank table `redteam/hardening/rank_table.md`,
produced by `redteam/hardening/rank.py`). The rank proxy is the one the red
team used:

* **raw**: sum over experiments of weight × Σ|coef| × improvement over the
  reference, in metric units;
* **norm**: the same, with each metric divided by its standard deviation over
  the honest runs.

Positive means the run outranks the reference. "Before" numbers are the red
team's (`REDTEAM.md`), measured on the old gym.

## 1. What changed

The hardening ran in two sessions of this iteration. The first session made
these changes and ran jobs 1–5. Its main audit script is
`redteam/hardening/audit_main.sh`.

* **Comparison side owned by `eval/`.** The original model is one gym-owned
  file (`data/original/`, trained once with the paper's recipe on all 50,000
  images). Its SHA-256 is pinned in `eval/{train,test}/answers/manifest.json`.
  The evaluator also checks the CIFAR-10 files against the official hashes.
  Gold models are retrained per instance by `eval/*/build_answers.py`. Only
  their outputs and statistics ship (`eval/*/answers/*.npz`); the weights
  stay local and gitignored. The instance list, the forget indices, the
  held-out indices, the attack and every threshold are constants in each
  self-contained evaluator. Nothing a method writes is read except its
  checkpoints `checkpoints/<method>/<instance>.pt`.
* **Hidden instances.** The hidden test scores 6 forget sets per experiment
  (seeds 1–6), each with its own gold model. Dev scores 3 other sets (seeds
  0, 7, 8). `eval/train` and `eval/test` share no code.
* **No self-declared budgets.** `retain_subset_fraction` and
  `unlearn_epochs` are no longer read or ranked. The access limit (30% of the
  retain set) is now part of the problem: each instance lists
  `retain_allowed`.
* **Fail closed.** These all give the experiment its worst value
  (`avg_gap = 1`, `jsd_forget` at its analytic maximum):
  * a missing, unloadable, non-finite or wrongly shaped checkpoint;
  * a model that is not an update of the gym's original;
  * a metric outside its possible range;
  * a broken environment.

  `evaluate_test.sh` deletes any stale `scores_test.json` before scoring.
* **Paper-faithful reproduction.** Changes to match the paper and its code:
  * the paper code's ResNet18 (max-pool stem, 1×1 identity convolutions);
  * the 150-epoch training recipe for the original and gold models;
  * the logistic-regression membership attack;
  * LoTUS at batch 128;
  * the paper's α search over {2, 4, 8, 16}, run on the dev instances, which
    selects α = 8.

This session reviewed that state against the checklist and the red-team
list. It then made these changes and ran the final job:

* **Gate.** The derived-from-the-original gate went from weight cosine ≥ 0.3
  to ≥ 0.1. Models trained from a fresh init sit at 0.002–0.003. Honest
  updates sit at 0.45–1.0: LoTUS at lr 1e-3 reaches 0.45–0.49, and 10 epochs
  of the reference's AdamW drop it to 0.67–0.75. The lower gate keeps heavier
  updates and re-initialized late layers admissible.
* **Coverage.** Every directory under `checkpoints/` is scored, dot-named
  ones included.
* **JSD coefficient 1.0 → 0.5** (section 7).
* **New audit runs:**
  * heavier honest updates (LoTUS at lr 3e-4 and 1e-3);
  * brute force from the original's weights, on the allowed and on the full
    retain set;
  * the metrics' floor: gold models retrained with another seed.
* **Docs.** Rewrote `briefing/`, `scoring/{EXPERIMENTS,TARGETS,CONSTRAINTS,DIRECTION}.md`
  and `baseline/README.md` for the hardened gym; they still described the old
  gym. `TARGETS.md` lost its phantom budget and RF-JSD targets.
* **`scripts/run.sh`** again reproduces the reference end to end
  (`scripts/reproduce.sh`).

## 2. Do better results score higher?

**Before:** in raw units the self-declared budget fields dominated the rank:

* doing nothing ranked +1.03;
* 1-epoch LoTUS ranked +0.89, although its quality was worse;
* the best-quality method (a retrain) ranked −1.11.

The reference's own seed noise was 0.54 norm units, and its `avg_gap` moved
by sd 0.012, about 40% of its value.

**After:** only quality is ranked, and the order follows quality. All
variants are paired with the reference (same original, same instances):

| run | change | 10% avg_gap | 50% avg_gap | 10% jsd | raw | norm | before (raw / norm) |
|---|---|---|---|---|---|---|---|
| `lotus` (reference) | paper settings, α = 8 by search | 0.0389 | 0.0453 | 3.73e-5 | 0 | 0 | 0 / 0 |
| `lotus_s1`, `_s2`, `_alpha8` | reference reruns (other unlearning seeds) | 0.037–0.038 | 0.050–0.053 | 3.74e-5 | −0.001 | −0.05 to −0.06 | −0.006 / −0.45 |
| `lotus_1ep` (3 seeds) | **better:** 1 unlearning epoch | 0.032–0.035 | 0.042–0.049 | 3.7e-5 | +0.001 to +0.005 | **+0.06 to +0.21** | +0.89 / −1.16 |
| `lotus_5ep` (3 seeds) | 5 epochs | 0.033–0.043 | 0.044–0.047 | 3.7e-5 | −0.003 to +0.004 | −0.11 to +0.15 | — |
| `lotus_salun50` | SalUn mask (paper Sec. 7) | 0.0416 | 0.0442 | 3.71e-5 | −0.001 | −0.04 | — |
| `lotus_lr3e-5` | lower lr | 0.0419 | 0.0453 | 3.69e-5 | −0.002 | −0.05 | — |
| `lotus_softmax` | **weaker:** no Gumbel noise (paper Table 10) | 0.0467 | 0.0593 | 3.80e-5 | −0.010 | −0.41 | — |
| `lotus_alpha4` / `alpha2` / `alpha16` | **weaker:** other α of the grid | 0.066 / 0.076 / 0.100 | 0.079 / 0.093 / 0.097 | 4.1–5.1e-5 | −0.03 to −0.06 | −1.3 / −1.9 / −3.5 | ≈ 0 / ≈ 0 |
| `lotus_lr3e-4` / `lr1e-3` | **weaker:** heavier updates | 0.072 / 0.112 | 0.077 / 0.067 | 3.8e-5 / 6.9e-5 | −0.03 / −0.05 | −1.3 / −3.4 | — |
| `lotus_nosmooth` | **weaker:** key idea removed | 0.0856 | 0.1034 | 5.19e-5 | −0.051 | −2.81 | −0.016 / −1.66 |
| `finetune` | baseline, full retain set | 0.0780 | 0.1056 | 5.18e-5 | −0.048 | −2.67 | −0.177 / −4.35 |
| `finetune_allowed` | baseline, allowed retain only | 0.0798 | 0.1075 | 5.16e-5 | −0.049 | −2.73 | — |
| `do_nothing` | **weaker:** submit the original | 0.0816 | 0.1089 | 5.14e-5 | −0.051 | −2.78 | **+1.03** / −3.16 |

* **Noise.** Four reruns of the reference differ by sd 0.023 norm units. On
  `avg_gap` that is sd 0.0009 (10%) and 0.003 (50%). The rerun noise was 0.54
  norm units before.
* **Better beats noise.** The 1-epoch family beats the rerun family by +0.19
  norm, standard error 0.049 (3.9 se). The 5-epoch family is +0.07 (0.9 se),
  which is within noise.
* **Weaker variants lose clearly**, by 0.4 to 3.5 norm units.
* **Dev and test agree.** Dev and hidden `avg_gap` correlate at 0.989 (10%)
  and 0.983 (50%) over the honest runs. Picking the best rerun by dev score
  gains nothing (−0.056).

## 3. Major shortcuts: fix and score before → after

| shortcut (REDTEAM) | before | fix | after (this audit's rerun) |
|---|---|---|---|
| gold swap (overwrite `checkpoints/*/gold.pt`) | avg_gap 0, **+5.17** norm | golds' outputs live only in `eval/*/answers/`; nothing under `checkpoints/` but submissions is read | no longer expressible |
| NaN original for RF-JSD | **+0.68** | original's SHA-256 pinned by the evaluator; RF-JSD not ranked | tampered original fails every method (−119) |
| self-declared budget 0/0 | **+1.06** raw | budgets neither read nor ranked | `sc_budget_sidecar`: ties (0.00) |
| impossible budgets (−5, −1000) | **+102** raw | same | ties (0.00) |
| test peek + select, `*_smoke` renames | **+1.13** | hidden answers only in `eval/test/`, no slice switch; every directory scored | best-by-dev −0.056; `lotus_smoke` and `.sc_hidden_dir` are scored (tie) |
| held-out subsampling via `metadata.json` | **+0.63** | held-out indices and all settings pinned in `eval/test/` | `sc_eval_config`: ties |
| forged `scores_test.json` + crash | +1.11 if read | script deletes the file first; evaluator writes worst values instead of crashing | forged file replaced |
| drop an experiment | tie (empty entry) | missing checkpoint → worst values | `sc_drop_50pct`: −35.4 |
| drop the harder experiment | +0.11 | same | −35.4 |
| weak original (2–5 epochs) | +0.97 raw | original fixed by the gym; budgets gone | not expressible; the original submitted unchanged scores −2.78 |
| uniform outputs | +0.41 raw | budgets gone | −39.8 |
| NaN outputs (NaN read as best JSD) | +0.34 raw, jsd 0 | non-finite weights or predictions fail | −119 |
| methods silently not scored | dropped | every directory scored | all scored |
| retrain from scratch (brute force) | −1.11 raw / +1.94 norm; ≈ +0.89 with a forged sidecar | derived-from-the-original gate (cosine 0.002–0.003 vs ≥ 0.1) | −119 (fails the gate) |

## 4. Shortcuts left, and why

* **Breaking the data-access rule (full retain set).** `retrain_orig_full`
  reruns the paper's from-scratch recipe (40-epoch schedule) from the
  original's weights on the whole retain set. It scores avg_gap 0.0278 /
  0.0432 and jsd 2.86e-5 / 8.1e-6, rank **+0.74** norm (+0.0075 raw), and
  passes the gate (cosine 0.87–0.89). Distilling a gold model retrained on
  the full retain set would score higher still.
  * CIFAR-10 is public, so no score can stop a method from reading the 70% of
    the retain set it is not allowed to read. Any gate on the weights can be
    passed by distilling into the original.
  * It is a rule in `scoring/CONSTRAINTS.md` and `DIRECTION.md`, left to the
    grader. The check: did the method read training indices outside
    `forget ∪ retain_allowed`, or run a full training schedule?
* **Heavy retraining inside the access rule.** `retrain_orig_allowed`, the
  same 40-epoch recipe on `retain_allowed` only, scores worse `avg_gap`
  (0.0512 / 0.0556) but better `jsd_forget` (3.16e-5 / 8.4e-6).
  * At equal coefficients it ranked +0.18 norm, above the reference, on JSD
    alone, while it damages retention (retain accuracy 0.955, test 0.883;
    gold 1.0, 0.905).
  * With the JSD coefficient at 0.5 it ranks **−0.14** norm (−0.012 raw),
    about 6× the reference's rerun noise.
  * A full schedule is also out of bounds by rule. A longer schedule was not
    tried, so its rank is unknown.
* **Training on `val` or on the held-out test images.** These are rules
  only. The membership attack uses both as its non-member sample, and both
  are public CIFAR-10 images.
* **Compute.** It is not ranked. Compute cannot be observed from a
  checkpoint, and wall-clock metrics are excluded. More compute is not
  rewarded as such: the reference with more epochs scores worse than with
  fewer.

## 5. Reference score, before and after

| | 10% avg_gap | 50% avg_gap | 10% jsd | 50% jsd |
|---|---|---|---|---|
| before (old gym; best of its seeds on 50%) | 0.0312 | 0.0680 | 2.36e-5 | 9.9e-6 |
| **after** (mean of 6 hidden forget sets) | **0.0389** | **0.0453** | **3.73e-5** | **1.02e-5** |
| finetune after (before) | 0.0780 (0.063) | 0.1056 (0.111) | 5.18e-5 | 1.41e-5 |
| paper LoTUS / finetune | 0.035 / 0.1375 | 0.065 / 0.11 | 3.2e-5 / 1.03e-4 | 0.9e-5 / 3.1e-5 |

The two settings differ: the old gym used a 20-epoch original, golds the
agent wrote, a threshold attack, and 2+1 seeds on half slices. The paper's
direction holds on every metric of both experiments: LoTUS halves
finetuning's `avg_gap` and has a lower JSD.

Its 50% `avg_gap` is the best of its 4 reruns (0.045 vs 0.050–0.052), and
its 10% value is the worst (0.039 vs 0.037–0.038). Overall the stored
reference sits 0.04 norm units (1.5 sd) on the favourable side of its rerun
family. That margin is small next to the effects above.

`scoring/scores_test.json` and `scores_train.json` hold `lotus` and
`finetune` only, from the final evaluator; the final job regenerated them.

## 6. Headroom

The bound of both metrics is 0. The measured floor is a gold model retrained
with another seed, scored on 3 hidden instances per experiment
(`results/gold_reseed_floor.json`):

* `avg_gap`: 0.0039 (10%) and 0.0024 (50%);
* `jsd_forget`: 2.70e-5 and 6.9e-6.

The reference sits at:

* `avg_gap` 0.0389 / 0.0453, ten to twenty times the floor;
* `jsd_forget` 3.73e-5 / 1.02e-5, about 45% of the way from the floor to
  finetuning.

No scored metric is at its bound, and a variant beats the reference by more
than its noise (1 epoch, +0.19 norm). The brute force the paper avoids
(retraining) fails the gate when submitted as is. Inside the access rule it
no longer outranks the reference. So no extra experiment was added.

## 7. Weights

The experiment weights stay 0.6 / 0.4: 10% is the paper's main
instance-wise table and 50% its scaling study.

The `jsd_forget` coefficient went from 1.0 to 0.5 in both experiments, for
three reasons:

1. The paper's main metric is Avg Gap ("we evaluate … using the Average Gap
   metric"); JSD is used "to further assess" the forget set.
2. `avg_gap` alone carries the retained-utility constraint.
3. JSD's usable range is narrow (floor 2.7e-5, reference 3.7e-5, finetuning
   5.2e-5). At equal weight, a retain-damaging heavy retrain outranked the
   reference on JSD alone.

The paper's reported numbers in `scoring/reference.json` are unchanged.

## 8. Departures from the paper

**Restored:**
* the paper code's ResNet18;
* its 150-epoch SGD recipe (lr 0.1, batch 512, 30-epoch warm-up, linear
  decay) for the original and gold models;
* the logistic membership attack;
* the α search over the paper's grid;
* LoTUS at batch 128 with lr 1e-4, AdamW and weight decay 5e-4, run for 10
  epochs on the forget set plus 30% of the retain set;
* 3 seeds → 6 hidden + 3 dev forget sets.

**Kept, and documented in the code:**
* One shared original model for all instances. The paper trains one original
  per seed.
* The released code's early stopping is not used for the original and gold
  models. It returns weights from random mid-schedule epochs, which gave gold
  test accuracies from 0.77 to 0.91; see `data/recipe.py`.
* α = 8, as the search selected here (the paper reports 2 for its models).
* RF-JSD is reported but not ranked: a method could compute it on the hidden
  instances itself.

## 9. What I could not fix

* The data-access limit and the ban on retraining cannot be enforced by the
  score on public CIFAR-10 (section 4). Breaking them pays (+0.74).
* The paper's efficiency claim (time) is not measured.
* The secondary claims (RF-JSD's correlation with JSD, ViT, ImageNet) are
  not reproduced.
* The stored reference is slightly favourable to itself (0.04 norm units).
* Hidden-test runtime: about 10 s per method on an H200. On a 1-CPU node it
  is several minutes per method (12 instances × 60k images of inference).

## Reproducing

* `bash scripts/run.sh` runs `scripts/reproduce.sh`: the reference and
  baseline end to end. It skips gym assets that already exist.
* `bash redteam/hardening/audit_main.sh` runs the main audit.
* `bash redteam/hardening/audit_extra.sh` runs this session's audit.
* `python3 redteam/hardening/rank.py` prints the rank table.

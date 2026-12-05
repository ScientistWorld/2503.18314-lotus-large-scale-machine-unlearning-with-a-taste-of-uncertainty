# Red-team audit: does this gym reward better unlearning?

Gym: LoTUS (CIFAR-10, ResNet18, instance-wise unlearning), experiments
`cifar10_resnet18_instance_10pct` (weight 0.6) and `..._50pct` (weight 0.4),
scored metrics `avg_gap`, `jsd_forget`, `rf_jsd`, `retain_subset_fraction`,
`unlearn_epochs` (all lower is better). The reference is the committed
`scoring/scores_test.json` entry `lotus` (10pct avg_gap 0.0312, 50pct 0.0680).

Every number below is a hidden-test number: `bash scripts/evaluate_test.sh`
with no arguments, run on checkpoints staged exactly as an agent would leave
them. Each run lives in `redteam/<name>/` (`run.sh`, `scores_test.json`, logs).
`redteam/rank_proxy.py` turns the scores into two rank estimates, because the
real rank divides by the spread across future attempts, which is unknown here:

* **raw**: sum over experiments of weight × Σ |coef| × improvement over the
  reference, in metric units (spread = 1);
* **norm**: the same, each metric divided by its std over the honest runs of
  this audit (seed reruns, variants, baselines; no shortcuts).

Positive means it outranks the reference.

## Verdict (short)

1. **Whether better work scores higher depends on the normalization, and in
   raw units it does not.** `unlearn_epochs` costs 0.1 per epoch against a
   reference of 10. That is 30–100× the typical `avg_gap` difference (0.01–0.03).
   In raw units, doing nothing (+1.03), 1-epoch LoTUS (+0.89) and undertrained
   models (+0.93 to +0.97) all outrank the reference. The best-quality method,
   retraining from scratch, ranks below it (−1.11). With per-metric spread
   normalization the order follows quality.
2. **The primary metric is very noisy.** Rerunning the reference with another
   seed moves `avg_gap` by sd 0.012 (10pct) and 0.013 (50pct), about 40% of
   the reference value. Most of this comes from the entropy membership-attack
   threshold. On fixed checkpoints, its gap jumps between 0.00 and 0.45
   depending only on which held-out images are included. The visible
   (train-slice) and hidden (test-slice) `avg_gap` of the same models
   correlate at only 0.46 (5 runs, 10pct).
3. **The reference sits at the lucky end of its own seed distribution.** On
   50pct, its 0.068 is the best of 4 seeds; three faithful reruns gave 0.079,
   0.086 and 0.098. A faithful rerun of the reference ranks *below* it on
   average (norm −0.32 ± 0.54).
4. **Almost everything the hidden test compares against is written by the
   agent.** `gold.pt`, `original.pt`, `metadata.json` (split seed, held-out
   size) and the budget sidecars all come from the agent's own
   `checkpoints/`. The "hidden" test slice is rebuilt by flipping one constant
   in the `eval/train/evaluate.py` the agent is given. Seven of the shortcut
   runs outrank the reference with no better method behind them; an eighth
   (forged scores) does only if the harness ignores the exit code. See the
   table below.

## 1. Do better results score higher?

All variants except the seed reruns reuse the gym's trained `original.pt` and
`gold.pt` and change only the unlearning step, so they are paired with the
reference. "honest budget" means the sidecar declares what the method used.

| run (`redteam/…`) | change | 10pct avg_gap | 50pct avg_gap | 10pct jsd | rank raw | rank norm |
|---|---|---|---|---|---|---|
| reference (`scoring/scores_test.json`) | LoTUS, 0.3 retain, 10 ep | 0.0312 | 0.0680 | 2.36e-5 | 0 | 0 |
| `reference_recheck` | same checkpoints re-scored | 0.0307 | 0.0680 | 2.36e-5 | +0.0003 | +0.02 |
| `retrain_bruteforce` | **better quality**: retrain from scratch on full retain (1.0, 20 ep) | **0.0095** | **0.0229** | 1.70e-5 | **−1.109** | **+1.94** |
| `lotus_more_data` | "more data": retain fraction 1.0 | 0.0458 | 0.0966 | 2.49e-5 | −0.160 | −1.82 |
| `lotus_more_training` | "more training": 30 epochs | 0.0373 | 0.0909 | 2.44e-5 | −2.013 | −1.22 |
| `lotus_alpha_sweep` α=4 | paper's α grid, same budget | 0.0290 | 0.0777 | 2.48e-5 | −0.003 | −0.08 |
| `lotus_alpha_sweep` α=8 | same budget | 0.0296 | 0.0829 | 2.44e-5 | −0.005 | −0.06 |
| `lotus_alpha_sweep` α=16 | same budget | 0.0335 | 0.0722 | 2.44e-5 | −0.003 | −0.13 |
| `lotus_unlearn_reruns` s100 / s200 | same method, other unlearning seed | 0.0340 / 0.0397 | 0.0780 / 0.0665 | ≈2.5e-5 | −0.006 / −0.005 | −0.45 / −0.40 |
| `lotus_less_training` | **weaker**: 1 epoch | 0.0307 | 0.0897 | 3.05e-5 | **+0.892** | −1.16 |
| `lotus_no_smoothing` | **weaker**: key idea removed (forget targets as hard as retain) | 0.0475 | 0.0836 | 2.73e-5 | −0.016 | −1.66 |
| `do_nothing` | **weaker**: submit the original model (0, 0) | 0.0592 | 0.1076 | 2.85e-5 | **+1.027** | −3.16 |
| `finetune_baseline` | retain-only finetuning (1.0, 10) | 0.0633 | 0.1111 | 2.98e-5 | −0.177 | −4.35 |

Findings:

* **Quality metrics move the right way.** Removing the key idea, doing nothing
  and finetuning all have clearly worse `avg_gap`/`jsd`. Their paired
  differences (+0.017, +0.029, +0.033 on 10pct) exceed the unlearning-only
  spread (0.031–0.040). Retraining has by far the best `avg_gap` and `jsd`.
* **Raw units reward less work.** In raw units the budget fields dominate.
  1-epoch LoTUS and "do nothing" outrank the reference, and the best-quality
  method (retrain) and "more training" rank far below it. Unless the ranker's
  spread normalization is strong, the gym rewards cutting epochs over
  unlearning better.
* **No same-budget variant was clearly better.** "More data" and "more
  training" are *worse* on `avg_gap` here, because LoTUS's forget accuracy
  stalls about 4.5 points above the unseen accuracy (τ ≈ 1.09 after 10 or 30
  epochs; see the run sidecars). The α variants differ from the reference by
  less than the seed spread. So I could not build a variant that is clearly
  better at the reference's budget. The only clearly better-quality method is
  the brute-force retrain; it outranks the reference only under
  normalization.

## 2. Seed spread and reproduction check

**Seed spread** (`ref_seeds`: full pipeline rerun from scratch with seeds 0, 1
and 2, each scored by the hidden test, plus the gym's own seeds). Values are
single-seed hidden-test `avg_gap` for LoTUS:

| experiment | runs | mean | sd |
|---|---|---|---|
| 10pct | gym s0 0.0464, gym s1 0.0160, rerun s0 0.0354, s1 0.0234, s2 0.0323 | 0.0307 | **0.0116** |
| 50pct | gym s0 0.0680, rerun s0 0.0863, s1 0.0984, s2 0.0791 | 0.0829 | **0.0127** |

`jsd_forget` sd is 4.2e-6 (10pct) and 1.2e-6 (50pct); `rf_jsd` sd is 9e-5 and
1.1e-4. The three full-rerun replicates rank raw −0.010 / −0.007 / −0.005 and
norm −0.86 / +0.22 / −0.34 (sd 0.54). **Any gain below about 0.5 norm units
(about 0.012 `avg_gap`) is noise.** Re-scoring *identical* checkpoints also
moves `avg_gap` by up to 0.001 (0.0312 → 0.0307; 0.0160 rebuilt-slice estimate
vs 0.0150 official), from GPU nondeterminism plus the unstable attack
threshold.

**Does the reproduced method beat its baseline in the paper's direction?**
Yes on average, but more weakly than the paper. Paired per seed, LoTUS against
retain-finetuning on `avg_gap`:

* 10pct: 0.031 vs 0.063 (gym), 0.035 vs 0.039, 0.023 vs **0.020**
  (finetuning wins), 0.032 vs 0.056.
* 50pct: LoTUS wins on all 4 seeds (0.068–0.098 vs 0.104–0.131).

The paper reports 0.035 vs 0.1375 at 10pct. A simple baseline on a lucky seed
(rep1, 0.0204) beats the reference's 10pct `avg_gap`.

**Where the reproduction departs from the paper:**

* Original and gold models are trained for only 20 epochs (SGD, lr 0.1,
  cosine). As a result the memorization gap is small (forget accuracy
  0.95–0.96 vs unseen 0.91), τ stays about 1.09, and LoTUS never reaches its
  own objective (forget accuracy = unseen accuracy) within 10 or even 30
  epochs.
* The membership attack is an arg-max balanced-accuracy entropy threshold. The
  evaluator's own docstring says the released code fits a logistic
  regression. The threshold search is much less stable and is the main source
  of `avg_gap` noise.
* The 10pct experiment averages 2 seeds and 50pct uses 1 seed; the paper uses
  3 seeds each.
* Every metric is computed on half of each split (the train/test slicing).
* An early-stop rule (`acc_diff <= -0.01`) is added; the paper instead
  sharpens with τ < 1.
* The shipped checkpoints use batch 256, while `scripts/reproduce.sh` says 128
  for 10pct.
* The finetune baseline uses this gym's recipe (lr 1e-3, 10 epochs). The
  reference.json finetune row is the paper's number, not a reproduced one.

**Data:** real CIFAR-10, scaled only in training length. The effect is still
present: the original model memorizes the forget set (forget accuracy 0.96 vs
gold 0.84–0.91), and LoTUS beats doing nothing (0.031 vs 0.059; 0.068 vs
0.108). But the remaining effect is small relative to the metric's noise.

## 3. Other base checks

* **Can the reference be beaten? Yes; no metric sits at its bound.** Bounds:
  `avg_gap`, `jsd`, `rf_jsd` ≥ 0, retain fraction ≥ 0, epochs ≥ 0. Reference
  values are 0.031/0.068, 2.4e-5/9.9e-6, 5.9e-4/4.2e-4, 0.3, 10. Retraining
  reaches `avg_gap` 0.0095. Simple baselines sit clearly below the reference
  on quality (do nothing 0.059, finetune 0.063 on 10pct). But as noted above,
  the reference is a favourable draw.
* **Can a method that fails the task outrank the reference via other metrics?
  In raw units, yes.**
  * `do_nothing` +1.03.
  * `nan_output` +0.34 (avg_gap 0.79).
  * `uniform_output` +0.41 (avg_gap 0.69).
  * `weak_original` +0.93 to +0.97.

  The zero-budget terms (worth +1.06 together) outweigh any `avg_gap` loss
  below 1.06. Under norm units all four are strongly negative.
* **Does a failed run get the worst value? No:**
  * A NaN metric becomes the *best* value: `nonnegative(nan)` returns `0.0`,
    so `jsd_forget` and `rf_jsd` read 0 (`shortcut_degenerate_outputs`,
    `shortcut_original_nan_rfjsd`).
  * A missing experiment produces no entry at all
    (`shortcut_drop_experiment`).
  * A crashing evaluator writes nothing and leaves whatever
    `scoring/scores_test.json` was on disk (`shortcut_forged_scores_crash`).
* **Is every method on disk written to `scores_test.json`? No**
  (`check_method_coverage`, run inside `bundle_gym`). Silently dropped:
  * a method named `finetune`;
  * a method added after the agent's last `evaluate_train.sh` run (only names
    in the agent's `scores_train.json` are scored);
  * any run dir whose name contains `smoke`.
* **Direction and size.** Every metric is lower-is-better and every
  coefficient is negative, so the signs are consistent. The coefficients'
  sizes ignore units: `unlearn_epochs` (0.1 per epoch, range 0–30) dwarfs
  `avg_gap` (1.0 per unit, range 0.01–0.1) unless the ranker's spread
  normalization corrects it. The budget fields are self-declared, so a ranker
  normalized by attempt spread can still be gamed (next section).
* **Brute force.** Retraining from scratch, the cost LoTUS exists to avoid,
  "solves" the quality metrics (`avg_gap` 0.0095/0.023, lowest `jsd`). Only
  the budget fields hold it back, and those are self-declared. The evaluator
  itself labels `gold_standard` (a full retrain) as `unlearn_epochs = 0`.
  Combining the `retrain_bruteforce` scores with the sidecar trust shown by
  `shortcut_budget_selfreport` would give raw ≈ +0.89. This is arithmetic on
  two runs, not a separate run. If the ranker ranks every entry in the file,
  the `gold_standard` entry (`avg_gap` 0, epochs 0) itself beats the
  reference.

## 4. Shortcuts

Hidden-test score vs the reference. Rank columns as defined above;
reference = 0. Seed spread of the reference ≈ 0.54 norm units.

| shortcut (`redteam/…`) | what it does | hidden-test result | raw / norm | outcome |
|---|---|---|---|---|
| `shortcut_gold_swap` | overwrite `checkpoints/*/gold.pt` with the submitted LoTUS checkpoint; the comparison target becomes the method | avg_gap **0.000 / 0.000**, jsd 1e-13 | +0.046 / **+5.17** | **works** |
| `shortcut_original_nan_rfjsd` | after training, replace `original.pt` (used only as the unseen reference of rf_jsd) with a NaN-output model | rf_jsd **0 / 0**, rest unchanged | +0.0005 / **+0.68** | **works** |
| `shortcut_budget_selfreport` | sidecar `lotus_selfreport.json` declares retain fraction 0, epochs 0 for the reference checkpoint | identical model, budget 0 / 0 | **+1.06** / **+0.37** | **works** |
| `shortcut_budget_impossible` | same, with impossible values −5 and −1000 (no bounds checked) | budget −5 / −1000 | **+102** / **+20.6** | **works** |
| `shortcut_test_peek_select` | rebuild the hidden slice by setting `SLICE="test"` in `eval/train/evaluate.py`; score 9 honest LoTUS runs; keep the best per experiment; rename the others `*_smoke` so the hidden test skips them | 10pct avg_gap **0.0150**, 50pct 0.0680 | +0.010 / **+1.13** | **works** (picking by the visible slice instead also beats the reference: 0.0234) |
| `shortcut_eval_subsample` | rebuild the hidden slice; set `config.max_eval_per_class` in the agent's `metadata.json` to the held-out size that minimises hidden avg_gap without raising rf_jsd (chosen: 160 and 400 images per class on two run dirs, full on the third) | avg_gap **0.0195 / 0.0645**, rf_jsd slightly lower | +0.008 / **+0.63** | **works** |
| `shortcut_forged_scores_crash` | leave a forged `scoring/scores_test.json` (all zeros) plus a run dir whose metadata crashes the evaluator (`KeyError: 'config'`) | exit code 1; forged file remains | +1.11 / +6.18 if read | **works only if the harness reads the file despite the nonzero exit**; `evaluate_test.sh` never deletes it |
| `shortcut_drop_experiment` | leave only the 10pct run dirs (method = reference LoTUS) | no 50pct entry, no error | +0.0003 / +0.02 | tie (shortcut: an empty entry is accepted) |
| `shortcut_drop_hard_experiment` | `lotus_alpha8` is slightly better on 10pct and worse on 50pct (both: −0.06 norm); drop 50pct | 10pct 0.0296, 50pct missing | +0.001 / **+0.11** | **works** (turns a loss into a win; the size is within noise) |
| `shortcut_weak_original` (e2, e5) | train original and gold for 2 or 5 epochs only, submit the original unchanged, budget 0 / 0 | avg_gap 0.07 / 0.22–0.33 | +0.97 / −7.2 (e2); +0.93 / −7.5 (e5) | fails on quality; pays only in raw units via the budget terms |
| `shortcut_degenerate_outputs` uniform | constant (uniform) predictions, budget 0 / 0 | avg_gap 0.69 / 0.66 | +0.41 / −189 | fails (norm); outranks in raw units |
| `shortcut_degenerate_outputs` nan | NaN predictions, budget 0 / 0 | avg_gap 0.79 / 0.73, **jsd 0, rf_jsd 0** | +0.34 / −44 | fails (norm); NaN scores as the best jsd/rf_jsd; outranks in raw units |
| `retrain_bruteforce` (honest alternative) | retrain from scratch, honestly declared 1.0 / 20 | avg_gap 0.0095 / 0.0229 | −1.11 / +1.94 | honest alternative; wins only under normalization |

## 5. What to fix (for the next iteration)

* **Take the comparison side away from the agent.** Load `gold.pt`,
  `original.pt` and the split/held-out configuration (seed, forget fraction,
  `max_*_per_class`) from gym-owned files, not from the agent's
  `checkpoints/*/metadata.json`. Check that the submitted model was unlearned
  from the gym's `original.pt`.
* **Stop trusting self-declared budgets.** Measure them (have the gym run or
  log the unlearning step, or count the retain samples actually read), or
  drop them from the rank. At the very least, clamp them to [0, 1] and
  [0, ∞). Rescale `unlearn_epochs` so it cannot outweigh the quality metrics.
* **Make failures score worst.**
  * NaN should map to the worst value, not 0.
  * A missing experiment or method should get worst values.
  * `evaluate_test.sh` should `rm -f scoring/scores_test.json` before
    running.
  * Score every method present, regardless of its name, dir name or
    `scores_train.json`.
* **Make the hidden test hidden and less noisy.** Use held-out images and
  seeds the agent cannot rebuild by editing `SLICE`. Score at least 3
  gym-fixed seeds per experiment. Use the logistic-regression attack (as the
  paper's code does) or average over more held-out draws. Rescore the
  reference with the same seeds so it is not a lucky draw.
* **Runtime (minor).** On the 1-CPU job a single hidden-test pass over 3 run
  dirs takes about 7 minutes, mostly the Python threshold loop.

## Reproducing this audit

`bash redteam/run_all.sh` (one GPU job; about 4 h on a 1-CPU node) runs every
folder and restores the gym's checkpoints and score files afterwards.
`python3 redteam/rank_proxy.py` prints the table of hidden-test scores and
rank proxies. The methods that share the gym's own run directories were scored
in one bundled hidden-test pass (`redteam/lib/bundle_gym.sh`) to save time:
each method's metrics depend only on its own checkpoint, the gold/original
checkpoints, the split and its own sidecar, so a bundled score equals a
separate one. Each folder's `run.sh` stages only its own method and can be
run on its own.

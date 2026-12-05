# Paper's Method

## Key Contribution

LoTUS (Logits Tempering Unlearning Strategy) unlearns directly in output
space. It treats excess confidence on training samples as the trace of
sample-specific memorization. It smooths the model's predictions on forget
samples until they are as uncertain as the original model is on unseen data,
while retain samples stay close to the original model.

## Approach (as implemented in `method/lotus.py`)

* Teacher = the frozen original model; student = a copy that is updated.
* At the start of each epoch, `tau_d = exp(alpha * (Acc(student, D_f) -
  Acc(teacher, D_u)))`, with accuracies rounded to two decimals as in the
  released code. If the difference drops to -0.01 or below, unlearning stops.
* Targets are Gumbel-softmax samples of the teacher's logits: temperature
  `tau_d` for forget samples, hard (one-hot) samples for retain samples. The
  student is trained with soft-label cross entropy against them (Eq. 12).
* AdamW, lr 1e-4, weight decay 5e-4, batch 128, 10 epochs, train-time
  augmentation. The data are the forget set plus the instance's
  `retain_allowed` subset (30% of the retain set). `D_u` is the unseen `val`
  set.
* `alpha` comes from the paper's only search: the grid {2, 4, 8, 16}, chosen to
  minimize Avg Gap without test data (`method/tune_alpha.py`, run on the dev
  instances). The search selects `alpha = 8` here (the paper reports 2 for
  its own models). The choice is stored in `method/alpha_selected.json`.

Ablation switches: `--transformer softmax` (Softmax with temperature instead
of Gumbel-Softmax, paper Sec. 15), `--no-smoothing`, and `--salun-sparsity`
(SalUn integration, paper Sec. 7).

## Reproduced Result (hidden test, 6 instances per experiment)

| | 10% avg_gap | 10% jsd_forget | 50% avg_gap | 50% jsd_forget |
|---|---|---|---|---|
| LoTUS (reference) | 0.0389 | 3.73e-5 | 0.0453 | 1.02e-5 |
| finetune (full retain) | 0.0780 | 5.18e-5 | 0.1056 | 1.41e-5 |
| paper LoTUS | 0.035 | 3.2e-5 | 0.065 | 0.9e-5 |
| paper finetune | 0.1375 | 1.03e-4 | 0.11 | 3.1e-5 |

As in the paper (Sec. 9), LoTUS keeps forget accuracy high (about 0.997, vs
about 0.90 for the gold model). Its gain comes from the membership attack:
the score falls from about 0.95 (original model) to 0.71-0.76, near the gold
models' 0.69-0.73.

## Main Claims

Output-space uncertainty calibration approximates gold-standard unlearning
while preserving retained utility, and it reads only 30% of the retain set.
Secondary claims: RF-JSD is a useful gold-free signal, and the method is
efficient on large models and datasets. Those are not reproduced here.

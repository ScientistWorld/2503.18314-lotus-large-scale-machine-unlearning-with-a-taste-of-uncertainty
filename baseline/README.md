# Baseline

`baseline/finetune.py`: retain-set finetuning of the gym's original model
(the paper's Finetuning baseline, Sec. 7 / Table 5 settings: SGD lr 1e-3,
momentum 0.9, weight decay 5e-4, 10 epochs, batch 128, train-time
augmentation). One checkpoint per instance under `checkpoints/finetune/`.

* `--retain full` (default, as in the paper) reads the whole retain set: more
  data than the gym's problem allows, so it is a privileged baseline.
* `--retain allowed` runs it under the gym's 30% access limit.

    bash scripts/baseline.sh [--method-name finetune] [--retain full|allowed]

Hidden test: avg_gap 0.0780 (10%) / 0.1056 (50%). The reference scores
0.0389 / 0.0453, and submitting the original model unchanged scores
0.0816 / 0.1089.

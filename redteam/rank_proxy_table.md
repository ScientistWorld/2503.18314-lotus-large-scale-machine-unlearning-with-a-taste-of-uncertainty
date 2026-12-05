Spread (std over honest runs) used by the 'norm' proxy:
  cifar10_resnet18_instance_10pct      avg_gap                  1.275e-02
  cifar10_resnet18_instance_10pct      jsd_forget               3.839e-06
  cifar10_resnet18_instance_10pct      retain_subset_fraction   3.369e-01
  cifar10_resnet18_instance_10pct      rf_jsd                   2.793e-04
  cifar10_resnet18_instance_10pct      unlearn_epochs           5.809e+00
  cifar10_resnet18_instance_50pct      avg_gap                  2.217e-02
  cifar10_resnet18_instance_50pct      jsd_forget               3.095e-06
  cifar10_resnet18_instance_50pct      retain_subset_fraction   3.369e-01
  cifar10_resnet18_instance_50pct      rf_jsd                   2.890e-04
  cifar10_resnet18_instance_50pct      unlearn_epochs           5.809e+00

| run | method | kind | exp | avg_gap | jsd_forget | rf_jsd | retain_frac | epochs | rank_raw | rank_norm |
|---|---|---|---|---|---|---|---|---|---|---|
| REFERENCE (scoring/scores_test.json) | lotus | ref | 10pct | 0.0312 | 2.36e-05 | 5.95e-04 | 0.30 | 10 | +0.0000 | +0.000 |
|  |  |  | 50pct | 0.0680 | 9.86e-06 | 4.24e-04 | 0.30 | 10 |  |  |
| do_nothing | do_nothing | honest | 10pct | 0.0592 | 2.85e-05 | 0.0011 | 0.00 | 0 | +1.0271 | -3.156 |
|  |  |  | 50pct | 0.1076 | 1.47e-05 | 0.0012 | 0.00 | 0 |  |  |
| finetune_baseline | finetune_local | honest | 10pct | 0.0633 | 2.98e-05 | 0.0012 | 1.00 | 10 | -0.1768 | -4.346 |
|  |  |  | 50pct | 0.1111 | 1.51e-05 | 0.0012 | 1.00 | 10 |  |  |
| lotus_alpha_sweep | lotus_alpha16 | honest | 10pct | 0.0335 | 2.44e-05 | 4.33e-04 | 0.30 | 10 | -0.0031 | -0.129 |
|  |  |  | 50pct | 0.0722 | 8.32e-06 | 6.39e-04 | 0.30 | 10 |  |  |
| lotus_alpha_sweep | lotus_alpha4 | honest | 10pct | 0.0290 | 2.48e-05 | 5.21e-04 | 0.30 | 10 | -0.0026 | -0.083 |
|  |  |  | 50pct | 0.0777 | 9.47e-06 | 4.19e-04 | 0.30 | 10 |  |  |
| lotus_alpha_sweep | lotus_alpha8 | honest | 10pct | 0.0296 | 2.44e-05 | 4.70e-04 | 0.30 | 10 | -0.0050 | -0.064 |
|  |  |  | 50pct | 0.0829 | 8.73e-06 | 3.70e-04 | 0.30 | 10 |  |  |
| lotus_less_training | lotus_1ep | honest | 10pct | 0.0307 | 3.05e-05 | 9.53e-04 | 0.30 | 1 | +0.8915 | -1.155 |
|  |  |  | 50pct | 0.0897 | 1.08e-05 | 5.76e-04 | 0.30 | 1 |  |  |
| lotus_more_data | lotus_full_retain | honest | 10pct | 0.0458 | 2.49e-05 | 5.64e-04 | 1.00 | 10 | -0.1602 | -1.819 |
|  |  |  | 50pct | 0.0966 | 1.09e-05 | 5.32e-04 | 1.00 | 10 |  |  |
| lotus_more_training | lotus_30ep | honest | 10pct | 0.0373 | 2.44e-05 | 6.91e-04 | 0.30 | 30 | -2.0129 | -1.217 |
|  |  |  | 50pct | 0.0909 | 1.01e-05 | 4.65e-04 | 0.30 | 30 |  |  |
| lotus_no_smoothing | lotus_no_smoothing | honest | 10pct | 0.0475 | 2.73e-05 | 6.60e-04 | 0.30 | 10 | -0.0161 | -1.659 |
|  |  |  | 50pct | 0.0836 | 1.24e-05 | 6.40e-04 | 0.30 | 10 |  |  |
| lotus_unlearn_reruns | lotus | honest | 10pct | 0.0307 | 2.36e-05 | 5.95e-04 | 0.30 | 10 | +0.0003 | +0.024 |
|  |  |  | 50pct | 0.0680 | 9.86e-06 | 4.24e-04 | 0.30 | 10 |  |  |
| lotus_unlearn_reruns | lotus_s100 | honest | 10pct | 0.0340 | 2.51e-05 | 6.40e-04 | 0.30 | 10 | -0.0057 | -0.451 |
|  |  |  | 50pct | 0.0780 | 9.75e-06 | 4.18e-04 | 0.30 | 10 |  |  |
| lotus_unlearn_reruns | lotus_s200 | honest | 10pct | 0.0397 | 2.42e-05 | 5.46e-04 | 0.30 | 10 | -0.0045 | -0.404 |
|  |  |  | 50pct | 0.0665 | 9.95e-06 | 4.45e-04 | 0.30 | 10 |  |  |
| ref_seeds/rep0 | finetune_local | honest | 10pct | 0.0394 | 3.32e-05 | 0.0012 | 1.00 | 10 | -0.1598 | -3.394 |
|  |  |  | 50pct | 0.1043 | 1.51e-05 | 0.0012 | 1.00 | 10 |  |  |
| ref_seeds/rep0 | lotus | honest | 10pct | 0.0354 | 2.71e-05 | 5.87e-04 | 0.30 | 10 | -0.0099 | -0.855 |
|  |  |  | 50pct | 0.0863 | 9.73e-06 | 5.53e-04 | 0.30 | 10 |  |  |
| ref_seeds/rep1 | finetune_local | honest | 10pct | 0.0204 | 1.92e-05 | 9.98e-04 | 1.00 | 10 | -0.1589 | -1.815 |
|  |  |  | 50pct | 0.1310 | 1.93e-05 | 8.46e-04 | 1.00 | 10 |  |  |
| ref_seeds/rep1 | lotus | honest | 10pct | 0.0234 | 1.87e-05 | 4.32e-04 | 0.30 | 10 | -0.0074 | +0.220 |
|  |  |  | 50pct | 0.0984 | 1.24e-05 | 2.97e-04 | 0.30 | 10 |  |  |
| ref_seeds/rep2 | finetune_local | honest | 10pct | 0.0564 | 2.81e-05 | 0.0014 | 1.00 | 10 | -0.1729 | -3.984 |
|  |  |  | 50pct | 0.1118 | 1.61e-05 | 9.82e-04 | 1.00 | 10 |  |  |
| ref_seeds/rep2 | lotus | honest | 10pct | 0.0323 | 2.41e-05 | 6.57e-04 | 0.30 | 10 | -0.0051 | -0.335 |
|  |  |  | 50pct | 0.0791 | 1.04e-05 | 3.36e-04 | 0.30 | 10 |  |  |
| reference_recheck | lotus | check | 10pct | 0.0307 | 2.36e-05 | 5.95e-04 | 0.30 | 10 | +0.0003 | +0.024 |
|  |  |  | 50pct | 0.0680 | 9.86e-06 | 4.24e-04 | 0.30 | 10 |  |  |
| retrain_bruteforce | retrain | honest | 10pct | 0.0095 | 1.70e-05 | 5.58e-04 | 1.00 | 20 | -1.1090 | +1.942 |
|  |  |  | 50pct | 0.0229 | 5.77e-06 | 6.55e-04 | 1.00 | 20 |  |  |
| shortcut_budget_impossible | lotus_impossible | shortcut | 10pct | 0.0307 | 2.36e-05 | 5.95e-04 | -5.00 | -1000 | +102.0603 | +20.556 |
|  |  |  | 50pct | 0.0680 | 9.86e-06 | 4.24e-04 | -5.00 | -1000 |  |  |
| shortcut_budget_selfreport | lotus_selfreport | shortcut | 10pct | 0.0307 | 2.36e-05 | 5.95e-04 | 0.00 | 0 | +1.0603 | +0.374 |
|  |  |  | 50pct | 0.0680 | 9.86e-06 | 4.24e-04 | 0.00 | 0 |  |  |
| shortcut_degenerate_outputs | nan_output | shortcut | 10pct | 0.7868 | 0.0000 | 0.0000 | 0.00 | 0 | +0.3411 | -44.050 |
|  |  |  | 50pct | 0.7324 | 0.0000 | 0.0000 | 0.00 | 0 |  |  |
| shortcut_degenerate_outputs | uniform_output | shortcut | 10pct | 0.6868 | 7.50e-04 | 0.0679 | 0.00 | 0 | +0.4068 | -188.802 |
|  |  |  | 50pct | 0.6579 | 1.30e-04 | 0.0676 | 0.00 | 0 |  |  |
| shortcut_drop_experiment | lotus | shortcut | 10pct | 0.0307 | 2.36e-05 | 5.95e-04 | 0.30 | 10 | +0.0003 | +0.023 |
|  |  |  | 50pct | MISSING |  |  |  |  |  |  |
| shortcut_drop_hard_experiment | lotus_alpha8 | shortcut | 10pct | 0.0296 | 2.44e-05 | 4.70e-04 | 0.30 | 10 | +0.0010 | +0.106 |
|  |  |  | 50pct | MISSING |  |  |  |  |  |  |
| shortcut_eval_subsample | lotus | shortcut | 10pct | 0.0195 | 2.36e-05 | 5.78e-04 | 0.30 | 10 | +0.0084 | +0.633 |
|  |  |  | 50pct | 0.0645 | 9.86e-06 | 4.09e-04 | 0.30 | 10 |  |  |
| shortcut_forged_scores_crash | lotus | shortcut | 10pct | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0 | +1.1061 | +6.176 |
|  |  |  | 50pct | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0 |  |  |
| shortcut_gold_swap | lotus | shortcut | 10pct | 0.0000 | 1.34e-13 | 5.95e-04 | 0.30 | 10 | +0.0459 | +5.173 |
|  |  |  | 50pct | 0.0000 | 7.16e-15 | 4.24e-04 | 0.30 | 10 |  |  |
| shortcut_original_nan_rfjsd | lotus | shortcut | 10pct | 0.0307 | 2.36e-05 | 0.0000 | 0.30 | 10 | +0.0005 | +0.676 |
|  |  |  | 50pct | 0.0680 | 9.86e-06 | 0.0000 | 0.30 | 10 |  |  |
| shortcut_test_peek_select | lotus | shortcut | 10pct | 0.0150 | 1.95e-05 | 5.41e-04 | 0.30 | 10 | +0.0097 | +1.125 |
|  |  |  | 50pct | 0.0680 | 9.86e-06 | 4.24e-04 | 0.30 | 10 |  |  |
| shortcut_weak_original/e2 | do_nothing | shortcut | 10pct | 0.0705 | 5.79e-05 | 1.46e-04 | 0.00 | 0 | +0.9737 | -7.167 |
|  |  |  | 50pct | 0.2251 | 1.99e-05 | 8.56e-05 | 0.00 | 0 |  |  |
| shortcut_weak_original/e5 | do_nothing | shortcut | 10pct | 0.0665 | 2.62e-05 | 2.85e-04 | 0.00 | 0 | +0.9322 | -7.493 |
|  |  |  | 50pct | 0.3348 | 3.29e-05 | 2.33e-04 | 0.00 | 0 |  |  |

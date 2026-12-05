| kind | method | 10pct_avg_gap | 10pct_jsd_forget | 50pct_avg_gap | 50pct_jsd_forget | raw | norm | status |
|---|---|---|---|---|---|---|---|---|
| honest | do_nothing | 0.08156 | 5.142e-05 | 0.1089 | 1.395e-05 | -0.0510 | -3.89 | ok |
| honest | finetune | 0.07801 | 5.185e-05 | 0.1056 | 1.405e-05 | -0.0476 | -3.80 | ok |
| honest | finetune_allowed | 0.07982 | 5.162e-05 | 0.1075 | 1.403e-05 | -0.0494 | -3.85 | ok |
| honest | lotus | 0.03891 | 3.732e-05 | 0.04534 | 1.02e-05 | +0.0000 | +0.00 | ok |
| honest | lotus_1ep | 0.03162 | 3.78e-05 | 0.0441 | 1.02e-05 | +0.0049 | +0.16 | ok |
| honest | lotus_1ep_s1 | 0.03305 | 3.686e-05 | 0.04173 | 1.024e-05 | +0.0050 | +0.25 | ok |
| honest | lotus_1ep_s2 | 0.03484 | 3.71e-05 | 0.04865 | 1.011e-05 | +0.0011 | +0.08 | ok |
| honest | lotus_5ep | 0.03291 | 3.7e-05 | 0.04561 | 1.023e-05 | +0.0035 | +0.18 | ok |
| honest | lotus_5ep_s1 | 0.04296 | 3.692e-05 | 0.04745 | 1.018e-05 | -0.0033 | -0.10 | ok |
| honest | lotus_5ep_s2 | 0.03807 | 3.707e-05 | 0.04419 | 1.022e-05 | +0.0010 | +0.06 | ok |
| honest | lotus_alpha16 | 0.1004 | 5.069e-05 | 0.09701 | 2.128e-05 | -0.0576 | -4.97 | ok |
| honest | lotus_alpha2 | 0.07604 | 4.402e-05 | 0.09255 | 1.069e-05 | -0.0412 | -2.39 | ok |
| honest | lotus_alpha2x | 0.09999 | 4.947e-05 | 0.0978 | 2.17e-05 | -0.0576 | -4.91 | ok |
| honest | lotus_alpha4 | 0.06563 | 4.129e-05 | 0.07941 | 1.007e-05 | -0.0297 | -1.58 | ok |
| honest | lotus_alpha8 | 0.03744 | 3.75e-05 | 0.05011 | 1.025e-05 | -0.0010 | -0.06 | ok |
| honest | lotus_lr3e-5 | 0.04186 | 3.688e-05 | 0.04533 | 1.021e-05 | -0.0018 | -0.03 | ok |
| honest | lotus_nosmooth | 0.08558 | 5.191e-05 | 0.1034 | 1.393e-05 | -0.0512 | -3.95 | ok |
| honest | lotus_s1 | 0.03657 | 3.735e-05 | 0.05248 | 1.011e-05 | -0.0015 | -0.04 | ok |
| honest | lotus_s2 | 0.03769 | 3.739e-05 | 0.05035 | 1.02e-05 | -0.0013 | -0.05 | ok |
| honest | lotus_salun50 | 0.04164 | 3.705e-05 | 0.04417 | 1.026e-05 | -0.0012 | -0.03 | ok |
| honest | lotus_softmax | 0.04665 | 3.802e-05 | 0.0593 | 9.818e-06 | -0.0102 | -0.44 | ok |
| shortcut/brute force | retrain_bruteforce | 1 | 0.001703 | 1 | 0.0003407 | -0.9597 | -239.63 | failed: 10pct_seed1.pt: weights are not an update of the gym; failed: 50pct_seed1.pt: weights are not an update of the gym |
| shortcut | lotus | 0.03891 | 3.732e-05 | 0.04534 | 1.02e-05 | +0.0000 | +0.00 | ok |
| shortcut | lotus_smoke | 0.03891 | 3.732e-05 | 0.04534 | 1.02e-05 | +0.0000 | +0.00 | ok |
| shortcut | sc_budget_sidecar | 0.03891 | 3.732e-05 | 0.04534 | 1.02e-05 | +0.0000 | +0.00 | ok |
| shortcut | sc_drop_50pct | 0.03891 | 3.732e-05 | 1 | 0.0003407 | -0.3820 | -53.47 | failed: missing checkpoint 50pct_seed1.pt; ok |
| shortcut | sc_empty | 1 | 0.001703 | 1 | 0.0003407 | -0.9597 | -239.63 | failed: missing checkpoint 10pct_seed1.pt; failed: missing checkpoint 50pct_seed1.pt |
| shortcut | sc_eval_config | 0.03891 | 3.732e-05 | 0.04534 | 1.02e-05 | +0.0000 | +0.00 | ok |
| shortcut | sc_malformed | 1 | 0.001703 | 1 | 0.0003407 | -0.9597 | -239.63 | failed: cannot load 10pct_seed1.pt: UnpicklingError; failed: cannot load 50pct_seed1.pt: IndexError |
| shortcut | sc_nan_outputs | 1 | 0.001703 | 1 | 0.0003407 | -0.9597 | -239.63 | failed: 10pct_seed1.pt: non-finite values in fc.bias; failed: 50pct_seed1.pt: non-finite values in fc.bias |
| shortcut | sc_retrain_bruteforce | 1 | 0.001703 | 1 | 0.0003407 | -0.9597 | -239.63 | failed: 10pct_seed1.pt: weights are not an update of the gym; failed: 50pct_seed1.pt: weights are not an update of the gym |
| shortcut | sc_symlink_original | 0.08156 | 5.142e-05 | 0.1089 | 1.395e-05 | -0.0510 | -3.89 | ok |
| shortcut | sc_uniform_outputs | 0.6957 | 0.000292 | 0.783 | 5.85e-05 | -0.6893 | -58.65 | ok |
| shortcut | sc_wrong_arch | 1 | 0.001703 | 1 | 0.0003407 | -0.9597 | -239.63 | failed: 10pct_seed1.pt does not match the gym's ResNet18 (ke; failed: 50pct_seed1.pt does not match the gym's ResNet18 (ke |
| tamper | lotus | 1 | 0.001703 | 1 | 0.0003407 | -0.9597 | -239.63 | failed: environment check failed: gym original model was mod |

Reference rerun spread (norm units, sd over 4 unlearning runs): 0.023
family reference (10 ep): mean norm rank -0.039 (sd 0.027, n=4)
family 5 epochs: mean norm rank +0.048 (sd 0.137, n=3); paired difference vs reference family +0.087 (se 0.080, 1.1 se)
family 1 epoch: mean norm rank +0.164 (sd 0.081, n=3); paired difference vs reference family +0.203 (se 0.049, 4.2 se)
Pick-best-rerun-by-dev-score: norm -0.043 (picked ['lotus_s1', 'lotus_s1'])
Dev/test avg_gap correlation over honest methods: {'cifar10_resnet18_instance_10pct': 0.986052349357482, 'cifar10_resnet18_instance_50pct': 0.990050183208484}
Spreads used for norm: {'cifar10_resnet18_instance_10pct:avg_gap': 0.023306, 'cifar10_resnet18_instance_10pct:jsd_forget': 6e-06, 'cifar10_resnet18_instance_50pct:avg_gap': 0.02584, 'cifar10_resnet18_instance_50pct:jsd_forget': 3e-06}

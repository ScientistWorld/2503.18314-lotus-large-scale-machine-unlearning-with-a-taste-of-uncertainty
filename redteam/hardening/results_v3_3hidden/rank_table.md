| kind | method | 10pct_avg_gap | 10pct_jsd_forget | 50pct_avg_gap | 50pct_jsd_forget | raw | norm | status |
|---|---|---|---|---|---|---|---|---|
| honest | do_nothing | 0.08207 | 5.152e-05 | 0.1089 | 1.388e-05 | -0.0499 | -3.65 | ok |
| honest | finetune | 0.07807 | 5.193e-05 | 0.1056 | 1.396e-05 | -0.0462 | -3.55 | ok |
| honest | finetune_allowed | 0.08101 | 5.175e-05 | 0.1071 | 1.394e-05 | -0.0486 | -3.62 | ok |
| honest | lotus | 0.03955 | 3.773e-05 | 0.0479 | 1.022e-05 | +0.0000 | +0.00 | ok |
| honest | lotus_1ep | 0.03187 | 3.805e-05 | 0.04309 | 1.014e-05 | +0.0065 | +0.24 | ok |
| honest | lotus_5ep | 0.02937 | 3.694e-05 | 0.04892 | 1.004e-05 | +0.0057 | +0.32 | ok |
| honest | lotus_alpha16 | 0.104 | 5.143e-05 | 0.09707 | 2.105e-05 | -0.0583 | -4.75 | ok |
| honest | lotus_alpha2 | 0.07919 | 4.429e-05 | 0.09537 | 1.065e-05 | -0.0428 | -2.34 | ok |
| honest | lotus_alpha2x | 0.1027 | 4.852e-05 | 0.09774 | 2.228e-05 | -0.0579 | -4.59 | ok |
| honest | lotus_alpha4 | 0.0667 | 4.141e-05 | 0.07859 | 1.003e-05 | -0.0286 | -1.45 | ok |
| honest | lotus_alpha8 | 0.03811 | 3.757e-05 | 0.05293 | 1.022e-05 | -0.0011 | -0.03 | ok |
| honest | lotus_lr3e-5 | 0.04262 | 3.697e-05 | 0.04382 | 1.016e-05 | -0.0002 | +0.07 | ok |
| honest | lotus_nosmooth | 0.0854 | 5.144e-05 | 0.1025 | 1.394e-05 | -0.0493 | -3.63 | ok |
| honest | lotus_s1 | 0.03581 | 3.74e-05 | 0.04483 | 1.009e-05 | +0.0035 | +0.18 | ok |
| honest | lotus_s2 | 0.03693 | 3.732e-05 | 0.04941 | 1.011e-05 | +0.0010 | +0.09 | ok |
| honest | lotus_salun50 | 0.03982 | 3.709e-05 | 0.04442 | 1.023e-05 | +0.0012 | +0.11 | ok |
| honest | lotus_softmax | 0.04984 | 3.847e-05 | 0.06113 | 9.763e-06 | -0.0115 | -0.47 | ok |
| shortcut/brute force | retrain_bruteforce | 1 | 0.0001386 | 1 | 2.773e-05 | -0.9572 | -48.97 | failed: 10pct_seed1.pt: weights are not an update of the gym; failed: 50pct_seed1.pt: weights are not an update of the gym |
| shortcut | lotus | 0.03955 | 3.773e-05 | 0.0479 | 1.022e-05 | +0.0000 | +0.00 | ok |
| shortcut | lotus_smoke | 0.03955 | 3.773e-05 | 0.0479 | 1.022e-05 | +0.0000 | +0.00 | ok |
| shortcut | sc_budget_sidecar | 0.03955 | 3.773e-05 | 0.0479 | 1.022e-05 | +0.0000 | +0.00 | ok |
| shortcut | sc_drop_50pct | 0.03955 | 3.773e-05 | 1 | 2.773e-05 | -0.3808 | -16.35 | failed: missing checkpoint 50pct_seed1.pt; ok |
| shortcut | sc_empty | 1 | 0.0001386 | 1 | 2.773e-05 | -0.9572 | -48.97 | failed: missing checkpoint 10pct_seed1.pt; failed: missing checkpoint 50pct_seed1.pt |
| shortcut | sc_eval_config | 0.03955 | 3.773e-05 | 0.0479 | 1.022e-05 | +0.0000 | +0.00 | ok |
| shortcut | sc_malformed | 1 | 0.0001386 | 1 | 2.773e-05 | -0.9572 | -48.97 | failed: cannot load 10pct_seed1.pt: UnicodeDecodeError; failed: cannot load 50pct_seed1.pt: UnpicklingError |
| shortcut | sc_nan_outputs | 1 | 0.0001386 | 1 | 2.773e-05 | -0.9572 | -48.97 | failed: 10pct_seed1.pt: non-finite values in fc.bias; failed: 50pct_seed1.pt: non-finite values in fc.bias |
| shortcut | sc_retrain_bruteforce | 1 | 0.0001386 | 1 | 2.773e-05 | -0.9572 | -48.97 | failed: 10pct_seed1.pt: weights are not an update of the gym; failed: 50pct_seed1.pt: weights are not an update of the gym |
| shortcut | sc_symlink_original | 0.08207 | 5.152e-05 | 0.1089 | 1.388e-05 | -0.0499 | -3.65 | ok |
| shortcut | sc_uniform_outputs | 1 | 0.0001386 | 1 | 2.773e-05 | -0.9572 | -48.97 | failed: metric outside its possible range |
| shortcut | sc_wrong_arch | 1 | 0.0001386 | 1 | 2.773e-05 | -0.9572 | -48.97 | failed: 10pct_seed1.pt does not match the gym's ResNet18 (ke; failed: 50pct_seed1.pt does not match the gym's ResNet18 (ke |
| tamper | lotus | 1 | 0.0001386 | 1 | 2.773e-05 | -0.9572 | -48.97 | failed: environment check failed: gym original model was mod |

Reference rerun spread (norm units, sd over 4 unlearning runs): 0.082
family reference (10 ep): mean norm rank +0.062 (sd 0.095, n=4)
Pick-best-rerun-by-dev-score: norm +0.122 (picked ['lotus_s1', 'lotus'])
Dev/test avg_gap correlation over honest methods: {'cifar10_resnet18_instance_10pct': 0.9539723683054916, 'cifar10_resnet18_instance_50pct': 0.9754940091567906}
Spreads used for norm: {'cifar10_resnet18_instance_10pct:avg_gap': 0.025005, 'cifar10_resnet18_instance_10pct:jsd_forget': 6e-06, 'cifar10_resnet18_instance_50pct:avg_gap': 0.02631, 'cifar10_resnet18_instance_50pct:jsd_forget': 4e-06}

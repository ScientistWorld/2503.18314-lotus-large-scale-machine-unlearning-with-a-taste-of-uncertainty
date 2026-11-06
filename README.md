# LoTUS: Large-Scale Machine Unlearning with a Taste of Uncertainty

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2503.18314"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2503.18314-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2503.18314](https://arxiv.org/abs/2503.18314) |
|:---|:---|
| **Domain** | Computer Vision / Machine Unlearning |
| **TL;DR** | LoTUS removes instance-level training influence by dynamically |

## Summary

The paper studies post-hoc machine unlearning for image classifiers. It proposes
an output-space method that increases prediction uncertainty on forget samples
up to a bound estimated from unseen data, rather than blindly damaging the
model. The paper evaluates CIFAR-10/100, TinyImageNet, MUFAC, and ImageNet1k,
and introduces RF-JSD for settings where a retrained gold model is unavailable.

## Problem

How can a trained image classifier remove the influence of designated training
instances without retraining the full model from scratch, while preserving
performance on retained training data and held-out test data?

## The paper's method

LoTUS performs machine unlearning directly in output space. It treats excessive
confidence on training samples as a sign of sample-specific memorization and
calibrates uncertainty so forgotten samples resemble unseen data while retained
samples remain close to the original model.

## Key results of the paper

- On CIFAR-10 with ResNet18 and a 10% forget set, LoTUS reports lower Average
- LoTUS uses only 30% of the retain pool during unlearning in the main
- RF-JSD is reported to correlate strongly with gold-standard JSD while avoiding

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +117.9 |
| `gpt-5.6-terra-xhigh` | -92.4 |
| `gpt-5.5-xhigh` | -137.0 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2503.18314 --mode innovate --agent claude-code
sw evaluate 2503.18314
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).


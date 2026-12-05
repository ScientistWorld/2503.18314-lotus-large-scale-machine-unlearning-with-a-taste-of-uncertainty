"""Unlearning instances of this gym (public).

An *instance* is one unlearning request on the gym's single original model:
a forget set (a stratified fraction of the CIFAR-10 training set drawn with a
fixed seed), the retain samples the unlearning step may read, and the unseen
(validation) images. Instances with role ``dev`` are scored by
``scripts/evaluate_train.sh``; instances with role ``test`` are scored by the
hidden test. A submission must contain one checkpoint per instance:

    checkpoints/<method_name>/<instance_name>.pt   (ResNet18 state_dict)

Retain access: only ``retain_allowed`` (a fixed 30% of the retain set) may be
read by an unlearning method. The other retain samples, the held-out test
images and the retrained gold models are not inputs of the problem.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from data.models import ResNet18

EXPERIMENTS = {
    "cifar10_resnet18_instance_10pct": 0.1,
    "cifar10_resnet18_instance_50pct": 0.5,
}
DEV_SEEDS = (0, 7, 8)
TEST_SEEDS = (1, 2, 3, 4, 5, 6)
RETAIN_ACCESS_FRACTION = 0.3
HELDOUT_SEED = 0

SPLIT_DIR = Path("data/splits")
ORIGINAL_PATH = Path("data/original/resnet18_cifar10_original.pt")
CHECKPOINTS_ROOT = Path("checkpoints")


def instance_name(forget_fraction: float, seed: int) -> str:
    return f"{int(round(forget_fraction * 100))}pct_seed{seed}"


def _build_registry() -> dict[str, dict]:
    registry = {}
    for experiment, fraction in EXPERIMENTS.items():
        for role, seeds in (("dev", DEV_SEEDS), ("test", TEST_SEEDS)):
            for seed in seeds:
                registry[instance_name(fraction, seed)] = {
                    "experiment": experiment,
                    "forget_fraction": fraction,
                    "seed": seed,
                    "role": role,
                }
    return registry


INSTANCES = _build_registry()


def instance_names(role: str | None = None) -> list[str]:
    return [name for name, info in INSTANCES.items() if role in (None, "all", info["role"])]


def load_heldout(split_dir: Path = SPLIT_DIR) -> dict[str, np.ndarray]:
    payload = json.loads((Path(split_dir) / "heldout.json").read_text())
    return {
        "val": np.asarray(payload["val_indices"], dtype=np.int64),
        "test": np.asarray(payload["test_indices"], dtype=np.int64),
    }


def load_instance(name: str, split_dir: Path = SPLIT_DIR) -> dict:
    """Inputs of one unlearning request (indices into the CIFAR-10 train/test sets)."""
    payload = json.loads((Path(split_dir) / f"{name}.json").read_text())
    heldout = load_heldout(split_dir)
    return {
        "name": name,
        **INSTANCES[name],
        "forget": np.asarray(payload["forget_indices"], dtype=np.int64),
        "retain_allowed": np.asarray(payload["retain_allowed_indices"], dtype=np.int64),
        "val": heldout["val"],
    }


def load_original(device: torch.device, path: Path = ORIGINAL_PATH) -> ResNet18:
    """The gym's original (pre-unlearning) model, in float32 and eval mode."""
    model = ResNet18(num_classes=10)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return model.to(device).eval()


def submission_path(method: str, instance: str, root: Path = CHECKPOINTS_ROOT) -> Path:
    return Path(root) / method / f"{instance}.pt"


def save_submission(model, method: str, instance: str, root: Path = CHECKPOINTS_ROOT) -> Path:
    path = submission_path(method, instance, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu()
             for k, v in model.state_dict().items()}
    torch.save(state, path)
    return path

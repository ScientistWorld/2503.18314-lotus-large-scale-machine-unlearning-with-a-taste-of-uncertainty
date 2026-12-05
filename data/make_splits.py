"""Generate the gym's fixed splits into data/splits/ (run once; output is committed).

* heldout.json: the CIFAR-10 test set split 50/50 per class into an unseen
  (validation) set and a held-out test set (as in the paper's code).
* <instance>.json: the forget set (a per-class fraction of the training set)
  and the retain subset an unlearning method may read (30% of the retain set,
  sampled uniformly as in the paper's code).

    python -m data.make_splits [--out-dir data/splits] [--force]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.cifar import DEFAULT_ROOT, load_cifar10
from data.instances import HELDOUT_SEED, INSTANCES, RETAIN_ACCESS_FRACTION, SPLIT_DIR


def stratified_half(labels: np.ndarray, seed: int):
    rng = np.random.default_rng([HELDOUT_SEED, seed, 7])
    first, second = [], []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        n = int(round(len(idx) * 0.5))
        first.extend(idx[:n].tolist())
        second.extend(idx[n:].tolist())
    return sorted(first), sorted(second)


def forget_split(labels: np.ndarray, fraction: float, seed: int):
    pct = int(round(fraction * 100))
    rng = np.random.default_rng([seed, pct])
    forget = []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        forget.extend(idx[: int(round(len(idx) * fraction))].tolist())
    forget = sorted(forget)
    retain = np.setdiff1d(np.arange(len(labels)), np.asarray(forget))
    rng_allowed = np.random.default_rng([seed, pct, 1])
    k = int(RETAIN_ACCESS_FRACTION * len(retain))
    allowed = sorted(rng_allowed.choice(retain, size=k, replace=False).tolist())
    return forget, retain.tolist(), allowed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_cifar10(args.data_root)

    heldout_path = args.out_dir / "heldout.json"
    if args.force or not heldout_path.exists():
        val, test = stratified_half(data["test_y"], HELDOUT_SEED)
        heldout_path.write_text(json.dumps({
            "description": "CIFAR-10 test set split per class: val = unseen set "
                           "available to methods, test = held-out evaluation images",
            "val_indices": val,
            "test_indices": test,
        }))
    for name, info in INSTANCES.items():
        path = args.out_dir / f"{name}.json"
        if path.exists() and not args.force:
            continue
        forget, retain, allowed = forget_split(data["train_y"], info["forget_fraction"], info["seed"])
        path.write_text(json.dumps({
            "name": name,
            **info,
            "num_forget": len(forget),
            "num_retain": len(retain),
            "num_retain_allowed": len(allowed),
            "forget_indices": forget,
            "retain_allowed_indices": allowed,
        }))
        print(f"{name}: forget {len(forget)} retain {len(retain)} allowed {len(allowed)}")


if __name__ == "__main__":
    main()

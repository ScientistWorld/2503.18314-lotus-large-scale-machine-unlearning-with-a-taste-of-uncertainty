"""Train the gym's original model (paper recipe, all 50k training images).

The output is committed (``data/original/``) and is the shared starting point
of every unlearning instance. Weights are stored in float16 to keep the file
small; ``data.instances.load_original`` loads them into a float32 model, and
that float16-rounded model *is* the original for every purpose in the gym.

    python -m data.train_original [--epochs 150] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data.cifar import DEFAULT_ROOT, DeviceImages, accuracy, load_cifar10
from data.instances import ORIGINAL_PATH, SPLIT_DIR, load_heldout
from data.recipe import train_from_scratch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--out", type=Path, default=ORIGINAL_PATH)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and not args.force:
        print(f"{args.out} exists; skipping (use --force to retrain)")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_cifar10(args.data_root)
    train = DeviceImages(data["train_x"], data["train_y"], device)
    heldout_images = DeviceImages(data["test_x"], data["test_y"], device)
    heldout = load_heldout(args.split_dir)
    model, stats = train_from_scratch(
        train, np.arange(len(train)), heldout_images, heldout["val"],
        seed=args.seed, epochs=args.epochs,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
             for k, v in model.state_dict().items()}
    torch.save(state, args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()

    # Report accuracies of the stored (float16-rounded) model.
    reloaded = type(model)().to(device)
    reloaded.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    reloaded.eval()
    all_train = torch.arange(len(train), device=device)
    info = {
        "file": str(args.out),
        "sha256": digest,
        "recipe": {"epochs": args.epochs, "batch_size": 512, "lr": 0.1, "momentum": 0.9,
                   "weight_decay": 5e-4, "warmup": 30, "early_stopping": None, "seed": args.seed,
                   "augmentation": "RandomCrop(32, padding=4), zero pad, no flip"},
        "epochs_run": stats["epochs_run"],
        "train_accuracy": accuracy(reloaded, train, all_train),
        "val_accuracy": accuracy(reloaded, heldout_images,
                                 torch.as_tensor(heldout["val"], device=device)),
        "test_accuracy": accuracy(reloaded, heldout_images,
                                  torch.as_tensor(heldout["test"], device=device)),
        "history": stats["history"],
    }
    (args.out.parent / "original_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()

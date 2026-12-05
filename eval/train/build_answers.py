"""Build this evaluator's answers (gym maintenance only; never run at test time).

For each instance scored here: retrain a gold model from scratch on the
instance's retain set with the paper's recipe (``data.recipe``), keep its
weights in ``gold_weights/`` (gitignored), and store what the evaluator needs
in ``answers/``: the forget indices and labels, the gold model's predicted
probabilities on the forget set and its forget/retain/test accuracy and
membership-attack score. The manifest also pins the SHA-256 of the gym's
original model.

    python -m eval.train.build_answers [--epochs 150] [--recompute]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.cifar import DEFAULT_ROOT, DeviceImages, load_cifar10
from data.recipe import train_from_scratch
from eval.train import evaluate as ev

GOLD_DIR = ev.HERE / "gold_weights"
SPLIT_DIR = Path("data/splits")
GOLD_SEED_OFFSET = 500


def gold_stats(gold, ev_train, ev_held, forget, retain, val_index, test_index, orig_means):
    forget_t = torch.as_tensor(forget, device=ev_train.device)
    retain_t = torch.as_tensor(retain, device=ev_train.device)
    forget_p = ev.predict_probs(gold, ev_train, forget_t)
    retain_p = ev.predict_probs(gold, ev_train, retain_t)
    val_p = ev.predict_probs(gold, ev_held, val_index)
    test_p = ev.predict_probs(gold, ev_held, test_index)
    forget_y = ev_train.y[forget_t].cpu()
    stats = {
        "forget_accuracy": ev.accuracy(forget_p, forget_y),
        "retain_accuracy": ev.accuracy(retain_p, ev_train.y[retain_t].cpu()),
        "test_accuracy": ev.accuracy(test_p, ev_held.y[test_index].cpu()),
        "val_accuracy": ev.accuracy(val_p, ev_held.y[val_index].cpu()),
        "mia": ev.logistic_mia(ev.entropy(retain_p),
                               torch.cat([ev.entropy(test_p), ev.entropy(val_p)]),
                               ev.entropy(forget_p)),
        "rf_jsd": ev.js_div(ev.class_mean_probs(forget_p, forget_y), orig_means),
    }
    return stats, forget_p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--answers-dir", type=Path, default=ev.ANSWERS_DIR)
    parser.add_argument("--gold-dir", type=Path, default=GOLD_DIR)
    parser.add_argument("--original", type=Path, default=ev.WORKSPACE / ev.ORIGINAL_REL)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--recompute", action="store_true",
                        help="recompute stored answers from existing gold weights")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_cifar10(args.data_root)
    train = DeviceImages(data["train_x"], data["train_y"], device)
    held = DeviceImages(data["test_x"], data["test_y"], device)
    ev_train = ev.Images(data["train_x"], data["train_y"], device)
    ev_held = ev.Images(data["test_x"], data["test_y"], device)
    heldout = json.loads((args.split_dir / "heldout.json").read_text())
    val = np.asarray(heldout["val_indices"], dtype=np.int64)
    test = np.asarray(heldout["test_indices"], dtype=np.int64)
    val_index = torch.as_tensor(val, device=device)
    test_index = torch.as_tensor(test, device=device)

    args.answers_dir.mkdir(parents=True, exist_ok=True)
    args.gold_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.answers_dir / "heldout.npz", val_indices=val.astype(np.int32),
             test_indices=test.astype(np.int32))

    original = ev.ResNet18()
    state = torch.load(args.original, map_location="cpu", weights_only=True)
    original.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    original.to(device).eval()
    orig_means = ev.class_mean_probs(ev.predict_probs(original, ev_held, test_index),
                                     ev_held.y[test_index].cpu())

    manifest_path = args.answers_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"instances": {}}
    for experiment, names in ev.EXPERIMENTS.items():
        for name in names:
            npz_path = args.answers_dir / f"{name}.npz"
            if npz_path.exists() and name in manifest["instances"] and not args.recompute:
                print(f"{name}: answers exist")
                continue
            split = json.loads((args.split_dir / f"{name}.json").read_text())
            forget = np.asarray(split["forget_indices"], dtype=np.int64)
            retain = np.setdiff1d(np.arange(ev.NUM_TRAIN), forget)
            gold_path = args.gold_dir / f"{name}.pt"
            training = {}
            if gold_path.exists():
                gold_state = torch.load(gold_path, map_location="cpu", weights_only=True)
                info_path = gold_path.with_suffix(".json")
                if info_path.exists():
                    training = json.loads(info_path.read_text())
            else:
                print(f"{name}: training gold on {retain.size} retain images", flush=True)
                # gold seeds differ from the original's (seed 0) for every instance
                model, stats = train_from_scratch(train, retain, held, val,
                                                  seed=GOLD_SEED_OFFSET + int(split["seed"]),
                                                  epochs=args.epochs)
                gold_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(gold_state, gold_path)
                training = {"epochs": args.epochs, "epochs_run": stats["epochs_run"],
                            "seconds": stats["seconds"], "history": stats["history"]}
                gold_path.with_suffix(".json").write_text(json.dumps(training))
            gold = ev.ResNet18()
            gold.load_state_dict(gold_state)
            gold.to(device).eval()
            stats, forget_p = gold_stats(gold, ev_train, ev_held, forget, retain,
                                         val_index, test_index, orig_means)
            np.savez_compressed(
                npz_path,
                forget_indices=forget.astype(np.int32),
                forget_labels=data["train_y"][forget].astype(np.int8),
                gold_forget_probs=forget_p.numpy().astype(np.float32),
            )
            manifest["instances"][name] = {
                "experiment": experiment,
                "file": npz_path.name,
                "num_forget": int(forget.size),
                "gold": stats,
                "gold_training": {k: v for k, v in training.items() if k != "history"},
            }
            print(f"{name}: gold {stats}", flush=True)
    manifest["original_sha256"] = ev.sha256_file(args.original)
    manifest["heldout_file"] = "heldout.npz"
    manifest["recipe"] = ("paper recipe (data/recipe.py): SGD lr 0.1 momentum 0.9 wd 5e-4, "
                          f"batch 512, {args.epochs} epochs, warmup 30 + linear decay, "
                          "early stop patience 50 on val loss, final weights")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

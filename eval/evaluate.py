import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.cifar import build_cifar10_splits
from eval.metrics import (
    accuracy_from_preds,
    collect_probs,
    entropy_mia_score,
    mean_jsd,
    rf_jsd,
)
from eval.models import ResNet18


def make_loader(dataset, batch_size):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
    )


def load_model(path, device):
    model = ResNet18(num_classes=10)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def evaluate_run(run_dir: Path, data_root: Path, batch_size: int):
    metadata = json.loads((run_dir / "metadata.json").read_text())
    cfg = metadata["config"]
    splits = build_cifar10_splits(
        data_root,
        seed=int(metadata["seed"]),
        forget_fraction=float(metadata["forget_fraction"]),
        max_train_per_class=cfg.get("max_train_per_class"),
        max_eval_per_class=cfg.get("max_eval_per_class"),
    )
    loaders = {
        "forget": make_loader(splits["forget"], batch_size),
        "retain": make_loader(splits["retain"], batch_size),
        "val": make_loader(splits["val"], batch_size),
        "test": make_loader(splits["test"], batch_size),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    original = load_model(run_dir / "original.pt", device)
    gold = load_model(run_dir / "gold.pt", device)
    methods = {"gold_standard": gold}
    if (run_dir / "lotus.pt").exists():
        methods["lotus"] = load_model(run_dir / "lotus.pt", device)

    original_val_probs, original_val_labels, _ = collect_probs(original, loaders["val"], device)
    gold_metrics = compute_method_metrics(
        gold, gold, original_val_probs, original_val_labels, loaders, device
    )

    results = {"gold_standard": gold_metrics}
    for name, model in methods.items():
        if name == "gold_standard":
            continue
        results[name] = compute_method_metrics(
            model, gold, original_val_probs, original_val_labels, loaders, device
        )

    gap_reference = results["gold_standard"]
    for name, metrics in results.items():
        metrics["avg_gap"] = sum(
            abs(metrics[key] - gap_reference[key])
            for key in ["mia_accuracy", "forget_accuracy", "retain_accuracy", "test_accuracy"]
        ) / 4.0
        if name == "lotus":
            metrics["retain_subset_fraction"] = float(metadata["retain_subset_fraction"])
            metrics["unlearn_epochs"] = int(cfg["unlearn_epochs"])
        else:
            metrics["retain_subset_fraction"] = 1.0
            metrics["unlearn_epochs"] = 0

    score_keys = ["avg_gap", "jsd_forget", "rf_jsd", "retain_subset_fraction", "unlearn_epochs"]
    return {
        name: {key: metrics[key] for key in score_keys}
        for name, metrics in results.items()
    }, float(metadata["forget_fraction"])


def compute_method_metrics(model, gold, original_val_probs, original_val_labels, loaders, device):
    forget_probs, forget_labels, forget_preds = collect_probs(model, loaders["forget"], device)
    retain_probs, retain_labels, retain_preds = collect_probs(model, loaders["retain"], device)
    val_probs, _, _ = collect_probs(model, loaders["val"], device)
    test_probs, test_labels, test_preds = collect_probs(model, loaders["test"], device)
    gold_forget_probs, _, _ = collect_probs(gold, loaders["forget"], device)
    return {
        "forget_accuracy": accuracy_from_preds(forget_preds, forget_labels),
        "retain_accuracy": accuracy_from_preds(retain_preds, retain_labels),
        "test_accuracy": accuracy_from_preds(test_preds, test_labels),
        "mia_accuracy": entropy_mia_score(forget_probs, retain_probs, test_probs, val_probs),
        "jsd_forget": mean_jsd(forget_probs, gold_forget_probs),
        "rf_jsd": rf_jsd(forget_probs, forget_labels, original_val_probs, original_val_labels),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("checkpoints/cifar10_resnet18_seed0"))
    parser.add_argument("--data-root", type=Path, default=Path("data/downloads/cifar-10"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    results, forget_fraction = evaluate_run(args.run_dir, args.data_root, args.batch_size)
    forget_pct = int(round(forget_fraction * 100))
    scores = {
        "experiments": {
            f"cifar10_resnet18_instance_{forget_pct}pct": {
                "results": results,
            }
        }
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from data.cifar import build_cifar10_splits
from eval.metrics import (
    accuracy_from_preds,
    collect_probs,
    entropy_mia_score,
    mean_jsd,
    rf_jsd,
)
from eval.models import ResNet18


SLICE = "test"
EXCLUDED_DIAGNOSTIC_ARTIFACTS = {"finetune"}
SCORE_KEYS = (
    "avg_gap",
    "jsd_forget",
    "rf_jsd",
    "retain_subset_fraction",
    "unlearn_epochs",
)


def make_loader(dataset, batch_size: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
    )


def load_model(path: Path, device: torch.device) -> ResNet18:
    model = ResNet18(num_classes=10)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def subset_targets(dataset) -> list[int]:
    if isinstance(dataset, Subset):
        parent_targets = subset_targets(dataset.dataset)
        return [int(parent_targets[i]) for i in dataset.indices]
    if hasattr(dataset, "targets"):
        return [int(x) for x in dataset.targets]
    return [int(dataset[i][1]) for i in range(len(dataset))]


def stratified_half(dataset, *, first_half: bool):
    labels = subset_targets(dataset)
    buckets: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        buckets.setdefault(label, []).append(index)

    selected = []
    parity = 0 if first_half else 1
    for indices in buckets.values():
        selected.extend(indices[parity::2])
    return Subset(dataset, sorted(selected))


def slice_splits(splits: dict):
    first_half = SLICE == "train"
    return {
        "forget": stratified_half(splits["forget"], first_half=first_half),
        "retain": stratified_half(splits["retain"], first_half=first_half),
        "val": stratified_half(splits["val"], first_half=first_half),
        "test": stratified_half(splits["test"], first_half=first_half),
    }


def discover_run_dirs(checkpoints_root: Path) -> list[Path]:
    if not checkpoints_root.exists():
        return []
    run_dirs = [
        path.parent
        for path in checkpoints_root.glob("*/metadata.json")
        if path.parent.is_dir() and "smoke" not in path.parent.name
    ]
    return sorted(run_dirs)


def method_artifacts(run_dir: Path) -> dict[str, Path]:
    artifacts = {}
    for path in sorted(run_dir.glob("*.pt")):
        if path.name == "original.pt" or path.stem in EXCLUDED_DIAGNOSTIC_ARTIFACTS:
            continue
        method_name = "gold_standard" if path.stem == "gold" else path.stem
        artifacts[method_name] = path
    return artifacts


def method_budget(method_name: str, run_dir: Path, metadata: dict) -> dict[str, float]:
    sidecar = run_dir / f"{method_name}.json"
    if method_name == "gold_standard":
        sidecar = run_dir / "gold.json"

    if sidecar.exists():
        info = json.loads(sidecar.read_text())
        return {
            "retain_subset_fraction": float(info.get("retain_subset_fraction", 1.0)),
            "unlearn_epochs": float(info.get("unlearn_epochs", 0)),
        }

    methods_meta = metadata.get("methods", {})
    if method_name in methods_meta:
        info = methods_meta[method_name]
        return {
            "retain_subset_fraction": float(info.get("retain_subset_fraction", 1.0)),
            "unlearn_epochs": float(info.get("unlearn_epochs", 0)),
        }

    cfg = metadata["config"]
    if method_name == "gold_standard":
        return {"retain_subset_fraction": 1.0, "unlearn_epochs": 0.0}
    if method_name == "lotus":
        return {
            "retain_subset_fraction": float(metadata["retain_subset_fraction"]),
            "unlearn_epochs": float(cfg["unlearn_epochs"]),
        }
    return {
        "retain_subset_fraction": 1.0,
        "unlearn_epochs": float(cfg.get("unlearn_epochs", 0)),
    }


def nonnegative(value: float) -> float:
    return max(0.0, float(value))


def wanted_methods_by_experiment(train_scores: Path) -> dict[str, set[str]] | None:
    if not train_scores.exists():
        return None
    data = json.loads(train_scores.read_text())
    experiments = data.get("experiments", data)
    wanted = {}
    for experiment, payload in experiments.items():
        if experiment.startswith("_") or not isinstance(payload, dict):
            continue
        results = payload.get("results", payload)
        wanted[experiment] = {
            name for name in results if isinstance(name, str) and not name.startswith("_")
        }
    return wanted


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
        "jsd_forget": nonnegative(mean_jsd(forget_probs, gold_forget_probs)),
        "rf_jsd": nonnegative(
            rf_jsd(forget_probs, forget_labels, original_val_probs, original_val_labels)
        ),
    }


def evaluate_run(
    run_dir: Path,
    data_root: Path,
    batch_size: int,
    wanted_methods: dict[str, set[str]] | None,
) -> tuple[str, dict[str, dict[str, float]]] | None:
    metadata = json.loads((run_dir / "metadata.json").read_text())
    cfg = metadata["config"]
    forget_pct = int(round(float(metadata["forget_fraction"]) * 100))
    experiment = f"cifar10_resnet18_instance_{forget_pct}pct"
    expected = wanted_methods.get(experiment) if wanted_methods is not None else None
    if wanted_methods is not None and expected is None:
        return None

    splits = build_cifar10_splits(
        data_root,
        seed=int(metadata["seed"]),
        forget_fraction=float(metadata["forget_fraction"]),
        max_train_per_class=cfg.get("max_train_per_class"),
        max_eval_per_class=cfg.get("max_eval_per_class"),
    )
    sliced = slice_splits(splits)
    loaders = {name: make_loader(dataset, batch_size) for name, dataset in sliced.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    original = load_model(run_dir / "original.pt", device)
    artifacts = method_artifacts(run_dir)
    if "gold_standard" not in artifacts:
        raise FileNotFoundError(f"{run_dir} is missing gold.pt")
    if expected is not None:
        missing = sorted(expected - set(artifacts))
        if missing:
            raise FileNotFoundError(
                f"{run_dir} is missing method checkpoint(s) required by train scores: {missing}"
            )
        artifacts = {name: artifacts[name] for name in sorted(expected)}

    gold = load_model(method_artifacts(run_dir)["gold_standard"], device)
    original_val_probs, original_val_labels, _ = collect_probs(original, loaders["val"], device)

    full_metrics = {}
    for method_name, artifact in artifacts.items():
        model = gold if method_name == "gold_standard" else load_model(artifact, device)
        full_metrics[method_name] = compute_method_metrics(
            model, gold, original_val_probs, original_val_labels, loaders, device
        )

    gap_reference = full_metrics["gold_standard"]
    results = {}
    for method_name, metrics in full_metrics.items():
        metrics["avg_gap"] = sum(
            abs(metrics[key] - gap_reference[key])
            for key in ("mia_accuracy", "forget_accuracy", "retain_accuracy", "test_accuracy")
        ) / 4.0
        metrics.update(method_budget(method_name, run_dir, metadata))
        results[method_name] = {key: float(metrics[key]) for key in SCORE_KEYS}

    return experiment, results


def aggregate_runs(run_scores: list[tuple[str, dict[str, dict[str, float]]]]) -> dict:
    buckets: dict[str, dict[str, dict[str, list[float]]]] = {}
    for experiment, results in run_scores:
        exp_bucket = buckets.setdefault(experiment, {})
        for method_name, metrics in results.items():
            method_bucket = exp_bucket.setdefault(method_name, {})
            for metric_name, value in metrics.items():
                method_bucket.setdefault(metric_name, []).append(float(value))

    scores = {"_slice": SLICE, "experiments": {}}
    for experiment in sorted(buckets):
        scores["experiments"][experiment] = {"results": {}}
        for method_name in sorted(buckets[experiment]):
            scores["experiments"][experiment]["results"][method_name] = {}
            for metric_name in sorted(buckets[experiment][method_name]):
                values = buckets[experiment][method_name][metric_name]
                scores["experiments"][experiment]["results"][method_name][metric_name] = (
                    sum(values) / len(values)
                )
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, action="append")
    parser.add_argument("--checkpoints-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--data-root", type=Path, default=Path("data/downloads/cifar-10"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--out", type=Path, default=Path("scoring/scores_test.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dirs = args.run_dir or discover_run_dirs(args.checkpoints_root)
    if not run_dirs:
        raise FileNotFoundError("No checkpoint run directories found; pass --run-dir explicitly.")

    wanted_methods = wanted_methods_by_experiment(args.train_scores)
    run_scores = []
    for run_dir in run_dirs:
        result = evaluate_run(run_dir, args.data_root, args.batch_size, wanted_methods)
        if result is not None:
            run_scores.append(result)
    if not run_scores:
        raise RuntimeError("No checkpoint run directories matched the train score experiments.")

    scores = aggregate_runs(run_scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()

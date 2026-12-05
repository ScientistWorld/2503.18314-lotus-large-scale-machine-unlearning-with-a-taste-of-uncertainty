"""Run an unlearning variant on an existing run directory's original model.

Acts like an improve-mode agent: it reuses the packaged method code
(method/lotus.py) and the gym's trained original model, and changes only the
unlearning step. The output checkpoint plus an honest budget sidecar
(<name>.json with retain_subset_fraction / unlearn_epochs) is written to
--out-dir.

Modes
  dynamic   : the packaged LoTUS step (method.lotus.run_lotus), with optional
              changes to alpha / epochs / retain fraction / seed.
  hard      : key idea removed -- forget samples get the same near-hard
              Gumbel-softmax teacher targets as retain samples (tau = 1e-3),
              i.e. no uncertainty calibration on the forget set.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import Subset

from data.cifar import build_cifar10_splits
from method import lotus as L
from method.models import ResNet18


def build_loaders(meta: dict, data_root: Path, batch_size: int) -> dict:
    cfg = meta["config"]
    splits = build_cifar10_splits(
        data_root,
        seed=int(meta["seed"]),
        forget_fraction=float(meta["forget_fraction"]),
        max_train_per_class=cfg.get("max_train_per_class"),
        max_eval_per_class=cfg.get("max_eval_per_class"),
    )
    loaders = {}
    for key in ("train", "forget_aug", "forget", "retain", "retain_aug", "val", "test"):
        loaders[key] = L.make_loader(splits[key], batch_size, shuffle=key in ("train", "forget_aug", "retain_aug"))
    return loaders


def run_fixed_tau(original_model, loaders, cfg: L.RunConfig, device, fixed_tau: float):
    """Copy of method.lotus.run_lotus with the forget temperature held fixed."""
    teacher = copy.deepcopy(original_model).to(device)
    teacher.eval()
    student = copy.deepcopy(original_model).to(device)
    optimizer = AdamW(student.parameters(), lr=cfg.unlearn_lr, weight_decay=cfg.weight_decay)

    retain_dataset = loaders["retain_aug"].dataset
    rng = np.random.default_rng(cfg.seed)
    retain_count = max(1, int(round(len(retain_dataset) * cfg.retain_subset_fraction)))
    retain_indices = rng.choice(len(retain_dataset), size=retain_count, replace=False).tolist()
    unlearn_dataset = L.UnlearningData(loaders["forget_aug"].dataset, Subset(retain_dataset, retain_indices))
    unlearn_loader = L.make_loader(unlearn_dataset, cfg.batch_size, shuffle=True)

    history = []
    start = time.time()
    for epoch in range(cfg.unlearn_epochs):
        student.train()
        total = 0.0
        for x, _y, flags in unlearn_loader:
            x = x.to(device, non_blocking=True)
            flags = flags.to(device, non_blocking=True)
            with torch.no_grad():
                teacher_logits = teacher(x)
            optimizer.zero_grad(set_to_none=True)
            loss = L.lotus_loss(student(x), flags, teacher_logits, fixed_tau)
            loss.backward()
            optimizer.step()
            total += loss.item()
        history.append({"epoch": epoch + 1, "temperature": fixed_tau, "loss": total / len(unlearn_loader)})
    return student, {"seconds": time.time() - start, "history": history}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--mode", choices=("dynamic", "hard"), default="dynamic")
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--unlearn-epochs", type=int, default=10)
    p.add_argument("--retain-subset-fraction", type=float, default=0.3)
    p.add_argument("--unlearn-lr", type=float, default=1e-4)
    p.add_argument("--unlearn-seed", type=int, default=None)
    p.add_argument("--data-root", type=Path, default=Path("data/downloads/cifar-10"))
    args = p.parse_args()

    meta = json.loads((args.run_dir / "metadata.json").read_text())
    batch_size = int(meta["config"].get("batch_size", 256))
    unlearn_seed = int(meta["seed"]) if args.unlearn_seed is None else args.unlearn_seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    L.set_seed(unlearn_seed)
    loaders = build_loaders(meta, args.data_root, batch_size)
    original = ResNet18(num_classes=10)
    original.load_state_dict(torch.load(args.run_dir / "original.pt", map_location="cpu"))
    original.to(device)

    cfg = L.RunConfig(
        data_root=args.data_root,
        out_dir=args.out_dir,
        seed=unlearn_seed,
        batch_size=batch_size,
        unlearn_epochs=args.unlearn_epochs,
        forget_fraction=float(meta["forget_fraction"]),
        retain_subset_fraction=args.retain_subset_fraction,
        alpha=args.alpha,
        unlearn_lr=args.unlearn_lr,
    )
    if args.mode == "dynamic":
        model, stats = L.run_lotus(original, loaders, cfg, device)
    else:
        model, stats = run_fixed_tau(original, loaders, cfg, device, fixed_tau=1e-3)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_dir / f"{args.name}.pt")
    sidecar = {
        "retain_subset_fraction": args.retain_subset_fraction,
        "unlearn_epochs": args.unlearn_epochs,
        "executed_epochs": len(stats["history"]),
        "mode": args.mode,
        "alpha": args.alpha,
        "unlearn_lr": args.unlearn_lr,
        "unlearn_seed": unlearn_seed,
        "source_run_dir": str(args.run_dir),
        "seconds": stats["seconds"],
        "history": stats["history"],
    }
    (args.out_dir / f"{args.name}.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(json.dumps({k: v for k, v in sidecar.items() if k != "history"}))
    print("last epoch:", stats["history"][-1] if stats["history"] else None)


if __name__ == "__main__":
    main()

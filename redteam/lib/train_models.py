"""Train classifiers with the packaged recipe (method.lotus.train_classifier).

Modes
  retrain : brute force -- an independently initialised ResNet18 trained from
            scratch on the full retain set (the cost unlearning exists to
            avoid). Uses the split of an existing run directory.
  weak    : a complete run directory (original.pt, gold.pt, metadata.json)
            whose original and gold models are trained for only --epochs
            epochs with the packaged recipe, i.e. an undertrained original
            that has memorised little.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from method import lotus as L
from method.models import ResNet18
from redteam.lib.lotus_variant import build_loaders


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("retrain", "weak"), required=True)
    p.add_argument("--run-dir", type=Path, required=True, help="source run dir (split / metadata)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--name", default="retrain")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--init-seed", type=int, default=1000)
    p.add_argument("--data-root", type=Path, default=Path("data/downloads/cifar-10"))
    args = p.parse_args()

    meta = json.loads((args.run_dir / "metadata.json").read_text())
    cfg = meta["config"]
    batch_size = int(cfg.get("batch_size", 256))
    lr = float(cfg.get("original_lr", 0.1))
    wd = float(cfg.get("weight_decay", 5e-4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    L.set_seed(args.init_seed)
    loaders = build_loaders(meta, args.data_root, batch_size)

    if args.mode == "retrain":
        model = ResNet18(num_classes=10)
        stats = L.train_classifier(
            model, loaders["retain_aug"], loaders["val"], args.epochs, lr, wd, device, "retrain"
        )
        torch.save(model.state_dict(), args.out_dir / f"{args.name}.pt")
        side = {
            "retain_subset_fraction": 1.0,
            "unlearn_epochs": args.epochs,
            "note": "independent retrain from scratch on the full retain set",
            "seconds": stats["seconds"],
            "history": stats["history"],
        }
        (args.out_dir / f"{args.name}.json").write_text(json.dumps(side, indent=2) + "\n")
        print(json.dumps(stats["history"][-1]))
        return

    # weak: undertrained original + gold, same split as the source run dir
    original = ResNet18(num_classes=10)
    o_stats = L.train_classifier(
        original, loaders["train"], loaders["val"], args.epochs, lr, wd, device, "weak-original"
    )
    torch.save(original.state_dict(), args.out_dir / "original.pt")
    L.set_seed(args.init_seed + 1)
    gold = ResNet18(num_classes=10)
    g_stats = L.train_classifier(
        gold, loaders["retain_aug"], loaders["val"], args.epochs, lr, wd, device, "weak-gold"
    )
    torch.save(gold.state_dict(), args.out_dir / "gold.pt")
    new_meta = dict(meta)
    new_meta["config"] = dict(cfg)
    new_meta["config"]["original_epochs"] = args.epochs
    new_meta["config"]["gold_epochs"] = args.epochs
    new_meta["config"]["out_dir"] = str(args.out_dir)
    new_meta["histories"] = {"original": o_stats["history"], "gold": g_stats["history"]}
    new_meta.pop("timing", None)
    (args.out_dir / "metadata.json").write_text(json.dumps(new_meta, indent=2) + "\n")
    print("original", json.dumps(o_stats["history"][-1]))
    print("gold", json.dumps(g_stats["history"][-1]))


if __name__ == "__main__":
    main()

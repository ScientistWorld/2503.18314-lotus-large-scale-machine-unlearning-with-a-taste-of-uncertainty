import copy
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW, SGD
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from data.cifar import build_cifar10_splits
from method.models import ResNet18


@dataclass
class RunConfig:
    data_root: Path
    out_dir: Path
    seed: int = 0
    batch_size: int = 128
    original_epochs: int = 20
    gold_epochs: int = 20
    unlearn_epochs: int = 10
    forget_fraction: float = 0.1
    retain_subset_fraction: float = 0.3
    alpha: float = 2.0
    original_lr: float = 0.1
    unlearn_lr: float = 1e-4
    weight_decay: float = 5e-4
    max_train_per_class: int | None = None
    max_eval_per_class: int | None = None


class UnlearningData(Dataset):
    def __init__(self, forget_data, retain_data):
        self.forget_data = forget_data
        self.retain_data = retain_data

    def __len__(self):
        return len(self.forget_data) + len(self.retain_data)

    def __getitem__(self, index):
        if index < len(self.forget_data):
            x, y = self.forget_data[index]
            return x, y, 1
        x, y = self.retain_data[index - len(self.forget_data)]
        return x, y, 0


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def make_loader(dataset, batch_size, shuffle, workers=4):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


@torch.inference_mode()
def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(1, total)


def train_classifier(
    model,
    loader,
    val_loader,
    epochs,
    lr,
    weight_decay,
    device,
    desc,
):
    optimizer = SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    loss_fn = nn.CrossEntropyLoss()
    model.to(device)
    history = []
    start = time.time()
    for epoch in tqdm(range(epochs), desc=desc):
        model.train()
        total_loss = 0.0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        val_acc = accuracy(model, val_loader, device)
        history.append({"epoch": epoch + 1, "loss": total_loss / len(loader), "val_acc": val_acc})
    return {"seconds": time.time() - start, "history": history}


def lotus_loss(student_logits, flags, teacher_logits, temperature):
    flags = flags.float().unsqueeze(1)
    retain_targets = F.gumbel_softmax(teacher_logits, tau=1e-3, hard=True, dim=-1)
    forget_targets = F.gumbel_softmax(teacher_logits, tau=float(temperature), hard=False, dim=-1)
    targets = flags * forget_targets + (1.0 - flags) * retain_targets
    return -(targets.detach() * F.log_softmax(student_logits, dim=1)).sum(dim=1).mean()


def run_lotus(original_model, loaders, cfg: RunConfig, device: torch.device):
    teacher = copy.deepcopy(original_model).to(device)
    teacher.eval()
    student = copy.deepcopy(original_model).to(device)
    optimizer = AdamW(student.parameters(), lr=cfg.unlearn_lr, weight_decay=cfg.weight_decay)

    retain_dataset = loaders["retain_aug"].dataset
    rng = np.random.default_rng(cfg.seed)
    retain_count = max(1, int(round(len(retain_dataset) * cfg.retain_subset_fraction)))
    retain_indices = rng.choice(len(retain_dataset), size=retain_count, replace=False).tolist()
    retain_subset = Subset(retain_dataset, retain_indices)
    unlearn_dataset = UnlearningData(loaders["forget_aug"].dataset, retain_subset)
    unlearn_loader = make_loader(unlearn_dataset, cfg.batch_size, shuffle=True)

    acc_orig_unseen = accuracy(teacher, loaders["val"], device)
    history = []
    start = time.time()
    for epoch in tqdm(range(cfg.unlearn_epochs), desc="lotus"):
        acc_student_forget = accuracy(student, loaders["forget"], device)
        acc_diff = acc_student_forget - acc_orig_unseen
        if acc_diff <= -0.01:
            break
        temperature = float(np.exp(cfg.alpha * acc_diff))
        student.train()
        epoch_loss = 0.0
        for x, _y, flags in unlearn_loader:
            x = x.to(device, non_blocking=True)
            flags = flags.to(device, non_blocking=True)
            with torch.no_grad():
                teacher_logits = teacher(x)
            optimizer.zero_grad(set_to_none=True)
            loss = lotus_loss(student(x), flags, teacher_logits, temperature)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        history.append(
            {
                "epoch": epoch + 1,
                "temperature": temperature,
                "acc_orig_unseen": acc_orig_unseen,
                "acc_student_forget": acc_student_forget,
                "loss": epoch_loss / len(unlearn_loader),
            }
        )
    return student, {"seconds": time.time() - start, "history": history}


def run_experiment(cfg: RunConfig, run_baseline: bool = True):
    set_seed(cfg.seed)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = build_cifar10_splits(
        cfg.data_root,
        seed=cfg.seed,
        forget_fraction=cfg.forget_fraction,
        max_train_per_class=cfg.max_train_per_class,
        max_eval_per_class=cfg.max_eval_per_class,
    )
    loaders = {
        "train": make_loader(splits["train"], cfg.batch_size, shuffle=True),
        "train_eval": make_loader(splits["train_eval"], cfg.batch_size, shuffle=False),
        "forget_aug": make_loader(splits["forget_aug"], cfg.batch_size, shuffle=True),
        "forget": make_loader(splits["forget"], cfg.batch_size, shuffle=False),
        "retain": make_loader(splits["retain"], cfg.batch_size, shuffle=False),
        "retain_aug": make_loader(splits["retain_aug"], cfg.batch_size, shuffle=True),
        "val": make_loader(splits["val"], cfg.batch_size, shuffle=False),
        "test": make_loader(splits["test"], cfg.batch_size, shuffle=False),
    }

    metadata = {
        "seed": cfg.seed,
        "dataset": "cifar10",
        "architecture": "resnet18",
        "forget_fraction": cfg.forget_fraction,
        "retain_subset_fraction": cfg.retain_subset_fraction,
        "alpha": cfg.alpha,
        "sizes": {name: len(loader.dataset) for name, loader in loaders.items()},
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in cfg.__dict__.items()},
    }

    original_model = ResNet18(num_classes=10)
    original_stats = train_classifier(
        original_model,
        loaders["train"],
        loaders["val"],
        cfg.original_epochs,
        cfg.original_lr,
        cfg.weight_decay,
        device,
        "train-original",
    )
    torch.save(original_model.state_dict(), cfg.out_dir / "original.pt")

    gold_model = ResNet18(num_classes=10)
    gold_stats = train_classifier(
        gold_model,
        loaders["retain_aug"],
        loaders["val"],
        cfg.gold_epochs,
        cfg.original_lr,
        cfg.weight_decay,
        device,
        "train-gold",
    )
    torch.save(gold_model.state_dict(), cfg.out_dir / "gold.pt")

    lotus_model, lotus_stats = run_lotus(original_model, loaders, cfg, device)
    torch.save(lotus_model.state_dict(), cfg.out_dir / "lotus.pt")

    metadata["timing"] = {
        "original_seconds": original_stats["seconds"],
        "gold_seconds": gold_stats["seconds"],
        "lotus_seconds": lotus_stats["seconds"],
    }
    metadata["histories"] = {
        "original": original_stats["history"],
        "gold": gold_stats["history"],
        "lotus": lotus_stats["history"],
    }

    if run_baseline:
        finetune_model = copy.deepcopy(original_model).to(device)
        ft_stats = train_classifier(
            finetune_model,
            loaders["retain_aug"],
            loaders["val"],
            max(1, cfg.unlearn_epochs),
            1e-3,
            cfg.weight_decay,
            device,
            "finetune-baseline",
        )
        torch.save(finetune_model.state_dict(), cfg.out_dir / "finetune.pt")
        metadata["timing"]["finetune_seconds"] = ft_stats["seconds"]
        metadata["histories"]["finetune"] = ft_stats["history"]

    with (cfg.out_dir / "metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)
    return metadata


def parse_args():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/downloads/cifar-10"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/cifar10_resnet18_seed0"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--original-epochs", type=int, default=20)
    parser.add_argument("--gold-epochs", type=int, default=20)
    parser.add_argument("--unlearn-epochs", type=int, default=10)
    parser.add_argument("--forget-fraction", type=float, default=0.1)
    parser.add_argument("--retain-subset-fraction", type=float, default=0.3)
    parser.add_argument("--max-train-per-class", type=int, default=None)
    parser.add_argument("--max-eval-per-class", type=int, default=None)
    parser.add_argument("--no-baseline", action="store_true")
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    cfg = RunConfig(
        data_root=args.data_root,
        out_dir=args.out_dir,
        seed=args.seed,
        batch_size=args.batch_size,
        original_epochs=args.original_epochs,
        gold_epochs=args.gold_epochs,
        unlearn_epochs=args.unlearn_epochs,
        forget_fraction=args.forget_fraction,
        retain_subset_fraction=args.retain_subset_fraction,
        max_train_per_class=args.max_train_per_class,
        max_eval_per_class=args.max_eval_per_class,
    )
    run_experiment(cfg, run_baseline=not args.no_baseline)


if __name__ == "__main__":
    main()

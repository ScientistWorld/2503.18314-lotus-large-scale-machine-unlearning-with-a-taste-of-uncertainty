"""Finetuning baseline (paper Sec. 7, Table 5): continue training the original
model on the retain set only, SGD lr 1e-3, momentum 0.9, weight decay 5e-4,
10 epochs, batch 128, train-time augmentation.

As in the paper, the baseline reads the *full* retain set by default. That is
privileged access compared with this gym's problem setting (methods may read
only ``retain_allowed``); ``--retain allowed`` runs it under the gym's
setting instead.

    python -m baseline.finetune [--method-name finetune] [--retain full|allowed]
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.cifar import DEFAULT_ROOT, DeviceImages, load_cifar10
from data.instances import (CHECKPOINTS_ROOT, ORIGINAL_PATH, SPLIT_DIR, instance_names,
                            load_instance, load_original, save_submission)

NUM_TRAIN = 50000


def finetune(original, train: DeviceImages, retain: np.ndarray, *, epochs: int, lr: float,
             batch_size: int, seed: int, device):
    torch.manual_seed(seed)
    gen_cpu = torch.Generator().manual_seed(seed)
    gen_dev = torch.Generator(device=device).manual_seed(seed + 1)
    model = copy.deepcopy(original).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    retain_t = torch.as_tensor(retain, device=device)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(int(retain_t.numel()), generator=gen_cpu).to(device)
        for b in range(0, int(retain_t.numel()), batch_size):
            x, y = train.batch(retain_t[perm[b:b + batch_size]], augment=True, generator=gen_dev)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            optimizer.step()
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method-name", default="finetune")
    parser.add_argument("--instances", default="all")
    parser.add_argument("--retain", choices=("full", "allowed"), default="full")
    parser.add_argument("--checkpoints-root", type=Path, default=CHECKPOINTS_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--original", type=Path, default=ORIGINAL_PATH)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    names = (instance_names(args.instances) if args.instances in ("all", "dev", "test")
             else args.instances.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    data = load_cifar10(args.data_root)
    train = DeviceImages(data["train_x"], data["train_y"], device)
    original = load_original(device, args.original)
    for name in names:
        out = args.checkpoints_root / args.method_name / f"{name}.pt"
        if args.skip_existing and out.exists():
            continue
        inst = load_instance(name, args.split_dir)
        if args.retain == "full":
            retain = np.setdiff1d(np.arange(NUM_TRAIN), inst["forget"])
        else:
            retain = inst["retain_allowed"]
        start = time.time()
        seed = args.seed * 100003 + int(inst["seed"]) * 101 + int(round(inst["forget_fraction"] * 100))
        model = finetune(original, train, retain, epochs=args.epochs, lr=args.lr,
                         batch_size=args.batch_size, seed=seed, device=device)
        save_submission(model, args.method_name, name, args.checkpoints_root)
        out.with_suffix(".json").write_text(json.dumps({
            "method": "finetune", "retain": args.retain, "retain_size": int(len(retain)),
            "epochs": args.epochs, "lr": args.lr, "seconds": time.time() - start}, indent=2))
        print(f"{args.method_name}/{name}: {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()

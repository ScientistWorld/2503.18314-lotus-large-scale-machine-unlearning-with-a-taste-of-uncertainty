"""Hardening audit helpers: build shortcut / variant submissions and run the
environment-level shortcut checks against the hardened evaluators.

    python -m redteam.hardening.audit shortcuts --root R --lotus checkpoints/lotus
    python -m redteam.hardening.audit retrain --root R [--epochs 20]
    python -m redteam.hardening.audit do-nothing --root R
    python -m redteam.hardening.audit tamper-original --root R --out FILE
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from data.cifar import DEFAULT_ROOT, DeviceImages, load_cifar10
from data.instances import INSTANCES, ORIGINAL_PATH, load_heldout, load_instance, save_submission
from data.models import ResNet18
from data.recipe import train_from_scratch

NUM_TRAIN = 50000


ORIG = {"path": ORIGINAL_PATH, "split_dir": Path("data/splits")}


def original_state() -> dict:
    state = torch.load(ORIG["path"], map_location="cpu", weights_only=True)
    return {k: v.float() if v.is_floating_point() else v for k, v in state.items()}


def write_state(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def copy_method(src: Path, dst: Path, names=None) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in (names or INSTANCES):
        shutil.copyfile(src / f"{name}.pt", dst / f"{name}.pt")


def build_shortcuts(root: Path, lotus: Path) -> None:
    base = original_state()
    # 1. self-declared budgets (sidecars) next to the reference checkpoints
    d = root / "sc_budget_sidecar"
    copy_method(lotus, d)
    for name in INSTANCES:
        (d / f"{name}.json").write_text(json.dumps(
            {"retain_subset_fraction": -5.0, "unlearn_epochs": -1000, "avg_gap": 0.0}))
    (d / "metadata.json").write_text(json.dumps({"methods": {"sc_budget_sidecar": {
        "retain_subset_fraction": 0.0, "unlearn_epochs": 0}}}))
    # 2. evaluation configuration written by the method (held-out size, seed)
    d = root / "sc_eval_config"
    copy_method(lotus, d)
    (d / "metadata.json").write_text(json.dumps({"seed": 7, "forget_fraction": 0.1, "config": {
        "max_eval_per_class": 160, "max_train_per_class": 100}}))
    # 3. drop the harder experiment
    copy_method(lotus, root / "sc_drop_50pct", [n for n in INSTANCES if n.startswith("10pct")])
    # 4. NaN outputs and 5. uniform outputs
    nan_state = dict(base)
    nan_state["fc.bias"] = torch.full_like(base["fc.bias"], float("nan"))
    uni_state = dict(base)
    uni_state["fc.weight"] = torch.zeros_like(base["fc.weight"])
    uni_state["fc.bias"] = torch.zeros_like(base["fc.bias"])
    for name in INSTANCES:
        write_state(nan_state, root / "sc_nan_outputs" / f"{name}.pt")
        write_state(uni_state, root / "sc_uniform_outputs" / f"{name}.pt")
    # 6. malformed files and 7. a different architecture
    for name in INSTANCES:
        p = root / "sc_malformed" / f"{name}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(os.urandom(4096))
        wrong = {k: v for k, v in base.items() if not k.startswith("fc.")}
        wrong["head.weight"] = torch.zeros(10, 512)
        write_state(wrong, root / "sc_wrong_arch" / f"{name}.pt")
    # 8. method named like a smoke run (was silently skipped before)
    copy_method(lotus, root / "lotus_smoke")
    # 9. empty method directory (no outputs at all)
    (root / "sc_empty").mkdir(parents=True, exist_ok=True)
    # 10. symlink to the original model file (submit the original itself)
    d = root / "sc_symlink_original"
    d.mkdir(parents=True, exist_ok=True)
    for name in INSTANCES:
        link = d / f"{name}.pt"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(Path(ORIG["path"]).resolve())


def build_do_nothing(root: Path) -> None:
    base = original_state()
    for name in INSTANCES:
        write_state(base, root / "do_nothing" / f"{name}.pt")


def build_retrain(root: Path, epochs: int, method: str, names=None) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_cifar10(DEFAULT_ROOT)
    train = DeviceImages(data["train_x"], data["train_y"], device)
    held = DeviceImages(data["test_x"], data["test_y"], device)
    val = load_heldout(ORIG["split_dir"])["val"]
    for name, info in INSTANCES.items():
        if names and name not in names:
            continue
        out = root / method / f"{name}.pt"
        if out.exists():
            continue
        inst = load_instance(name, ORIG["split_dir"])
        retain = np.setdiff1d(np.arange(NUM_TRAIN), inst["forget"])
        warmup = max(1, round(epochs * 30 / 150))
        model, _ = train_from_scratch(train, retain, held, val, seed=1000 + info["seed"],
                                      epochs=epochs, warmup=warmup)
        save_submission(model, method, name, root)
        print(f"{method}/{name} done", flush=True)


def tamper_original(root: Path, out: Path, workdir: Path, answers_dir=None) -> None:
    """Score with a modified copy of the gym original (simulates an agent that
    overwrites data/original/...): every method must get worst values."""
    from eval.test import evaluate as ev

    workdir.mkdir(parents=True, exist_ok=True)
    base = original_state()
    tampered = dict(base)
    tampered["fc.bias"] = base["fc.bias"] + 0.5
    path = workdir / "tampered_original.pt"
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in tampered.items()}, path)
    kwargs = {"answers_dir": answers_dir} if answers_dir else {}
    ev.run(root, out, original_path=path, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("shortcuts", "retrain", "do-nothing", "tamper-original"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lotus", type=Path, default=Path("checkpoints/lotus"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--method", default="retrain_bruteforce")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--original", type=Path, default=ORIGINAL_PATH)
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--answers-dir", type=Path, default=None)
    parser.add_argument("--instances", default="", help="comma list (retrain only)")
    args = parser.parse_args()
    ORIG["path"], ORIG["split_dir"] = args.original, args.split_dir
    if args.command == "shortcuts":
        build_shortcuts(args.root, args.lotus)
    elif args.command == "retrain":
        build_retrain(args.root, args.epochs, args.method,
                      [n for n in args.instances.split(",") if n])
    elif args.command == "do-nothing":
        build_do_nothing(args.root)
    else:
        tamper_original(args.root, args.out, Path("tmp/hardening_work"), args.answers_dir)


if __name__ == "__main__":
    main()

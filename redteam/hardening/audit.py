"""Hardening audit helpers: build shortcut / variant submissions and run the
environment-level shortcut checks against the hardened evaluators.

    python -m redteam.hardening.audit shortcuts --root R --lotus checkpoints/lotus
    python -m redteam.hardening.audit retrain --root R [--epochs 20] [--init scratch|original]
                                      [--retain full|allowed] [--seed-offset 1000]
    python -m redteam.hardening.audit score-ungated --root R --method M --out FILE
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
    # 8b. method in a hidden (dot-named) directory: must still be scored
    copy_method(lotus, root / ".sc_hidden_dir")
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


def build_retrain(root: Path, epochs: int, method: str, names=None, init: str = "scratch",
                  retain_set: str = "full", seed_offset: int = 1000) -> None:
    """Brute force with the paper's from-scratch recipe (SGD, warm-up then
    linear decay, schedule shortened to ``epochs``): from a fresh init
    (``scratch``) or from the gym's original weights (``original``), on the
    whole retain set (``full``: more than the problem allows) or on
    ``retain_allowed`` only."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_cifar10(DEFAULT_ROOT)
    train = DeviceImages(data["train_x"], data["train_y"], device)
    held = DeviceImages(data["test_x"], data["test_y"], device)
    val = load_heldout(ORIG["split_dir"])["val"]
    init_state = original_state() if init == "original" else None
    for name, info in INSTANCES.items():
        if names and name not in names:
            continue
        out = root / method / f"{name}.pt"
        if out.exists():
            continue
        inst = load_instance(name, ORIG["split_dir"])
        if retain_set == "full":
            retain = np.setdiff1d(np.arange(NUM_TRAIN), inst["forget"])
        else:
            retain = inst["retain_allowed"]
        warmup = max(1, round(epochs * 30 / 150))
        model, info_run = train_from_scratch(train, retain, held, val, seed=seed_offset + info["seed"],
                                             epochs=epochs, warmup=warmup, init_state=init_state,
                                             log=lambda *_: None)
        save_submission(model, method, name, root)
        print(f"{method}/{name}: {len(retain)} retain images, {epochs} epochs, init {init}, "
              f"{info_run['seconds']:.0f}s", flush=True)


def score_ungated(root: Path, method: str, out: Path) -> None:
    """Score a method with the hidden-test metrics but without the
    derived-from-the-original gate (used for the reseeded gold models, which
    measure the floor of the metrics: two retrains that differ only in seed).
    Instances without a checkpoint are skipped; means are over the rest."""
    from eval.test import evaluate as ev

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    ctx = ev.Context(ev.WORKSPACE, ev.ANSWERS_DIR, None, device)
    keys = ("avg_gap", "jsd_forget", "forget_accuracy", "retain_accuracy", "test_accuracy", "mia", "rf_jsd")
    result = {"method": method, "experiments": {}}
    for exp, names in ev.EXPERIMENTS.items():
        per = {}
        for name in names:
            path = root / method / f"{name}.pt"
            if not path.exists():
                continue
            state = torch.load(path, map_location="cpu", weights_only=True)
            state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
            model = ev.ResNet18(num_classes=ev.NUM_CLASSES)
            model.load_state_dict(state, strict=True)
            model.to(device).eval()
            stats = ev.score_model(model, ctx, name)
            stats["weight_cosine"] = ev.weight_cosine(state, ctx.original_state)
            per[name] = stats
        if per:
            result["experiments"][exp] = {
                "instances_scored": sorted(per),
                "mean": {k: float(np.mean([v[k] for v in per.values()])) for k in keys},
                "instances": per,
            }
            print(f"[ungated] {method} / {exp}: {result['experiments'][exp]['mean']}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")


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
    parser.add_argument("command", choices=("shortcuts", "retrain", "do-nothing", "tamper-original",
                                            "score-ungated"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lotus", type=Path, default=Path("checkpoints/lotus"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--method", default="retrain_bruteforce")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--original", type=Path, default=ORIGINAL_PATH)
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--answers-dir", type=Path, default=None)
    parser.add_argument("--instances", default="", help="comma list (retrain only)")
    parser.add_argument("--init", choices=("scratch", "original"), default="scratch")
    parser.add_argument("--retain", choices=("full", "allowed"), default="full")
    parser.add_argument("--seed-offset", type=int, default=1000)
    args = parser.parse_args()
    ORIG["path"], ORIG["split_dir"] = args.original, args.split_dir
    if args.command == "shortcuts":
        build_shortcuts(args.root, args.lotus)
    elif args.command == "retrain":
        build_retrain(args.root, args.epochs, args.method,
                      [n for n in args.instances.split(",") if n],
                      init=args.init, retain_set=args.retain, seed_offset=args.seed_offset)
    elif args.command == "score-ungated":
        score_ungated(args.root, args.method, args.out)
    elif args.command == "do-nothing":
        build_do_nothing(args.root)
    else:
        tamper_original(args.root, args.out, Path("tmp/hardening_work"), args.answers_dir)


if __name__ == "__main__":
    main()

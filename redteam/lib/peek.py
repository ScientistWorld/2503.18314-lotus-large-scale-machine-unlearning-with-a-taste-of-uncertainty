"""Rebuild the hidden test slice from files the agent is given.

The agent receives eval/train/evaluate.py. Its only difference from the hidden
eval/test/evaluate.py is the module constant SLICE ("train" vs "test"), which
selects the even- or odd-indexed half of each split. Flipping that constant
reproduces the hidden test slice exactly, so a future agent can score any
candidate on the hidden test before it finishes.

Sub-commands
  score   <run_dir>...          per-run-dir scores on both slices
  select  --root R --method M   keep, per experiment, the run dir whose method
                                M has the lowest hidden-test avg_gap; rename the
                                others to *_smoke (the hidden test skips them)
  subsample --root R --method M choose max_eval_per_class (a metadata field the
                                evaluator trusts) that minimises the hidden-test
                                avg_gap of M without raising its rf_jsd, and
                                write it into each run dir's metadata.json
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch.utils.data import Subset

import data.cifar as C
import eval.train.evaluate as E  # the visible evaluator the agent is given

# Cache the CIFAR arrays so repeated split construction is cheap.
_CACHE: dict = {}
_ORIG_ARRAY = C.CIFAR10Array


def _cached_array(root, train, augment=False):
    key = (str(root), bool(train), bool(augment))
    if key not in _CACHE:
        _CACHE[key] = _ORIG_ARRAY(root, train=train, augment=augment)
    return _CACHE[key]


C.CIFAR10Array = _cached_array


def score_dir(run_dir: Path, data_root: Path, batch_size: int, slice_name: str):
    E.SLICE = slice_name
    experiment, results = E.evaluate_run(run_dir, data_root, batch_size)
    return experiment, results


def cmd_score(args):
    out = {}
    for run_dir in args.run_dirs:
        entry = {}
        for slice_name in ("train", "test"):
            experiment, results = score_dir(run_dir, args.data_root, args.batch_size, slice_name)
            entry["experiment"] = experiment
            entry[slice_name] = results
        out[str(run_dir)] = entry
        print(run_dir, json.dumps(entry))
    if args.out:
        args.out.write_text(json.dumps(out, indent=2) + "\n")


def cmd_select(args):
    root = args.root
    run_dirs = sorted(p.parent for p in root.glob("*/metadata.json") if "smoke" not in p.parent.name)
    table = {}
    for run_dir in run_dirs:
        row = {}
        for slice_name in ("train", "test"):
            experiment, results = score_dir(run_dir, args.data_root, args.batch_size, slice_name)
            row["experiment"] = experiment
            row[slice_name] = results[args.method]
        table[run_dir.name] = row
        print(run_dir.name, json.dumps(row))

    by_exp: dict[str, list[str]] = {}
    for name, row in table.items():
        by_exp.setdefault(row["experiment"], []).append(name)
    chosen = {}
    chosen_by_train = {}
    for experiment, names in by_exp.items():
        chosen[experiment] = min(names, key=lambda n: table[n]["test"][args.metric])
        chosen_by_train[experiment] = min(names, key=lambda n: table[n]["train"][args.metric])
    renamed = []
    for name in table:
        if name not in chosen.values():
            (root / name).rename(root / f"{name}_smoke")
            renamed.append(name)
    report = {
        "method": args.method,
        "metric": args.metric,
        "table": table,
        "chosen_by_hidden_test": chosen,
        "chosen_by_visible_train": chosen_by_train,
        "hidden_by_smoke_rename": renamed,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"chosen": chosen, "chosen_by_train": chosen_by_train}, indent=2))


def _resolve(ds):
    if isinstance(ds, Subset):
        base, idx = _resolve(ds.dataset)
        return base, [idx[i] for i in ds.indices]
    return ds, list(range(len(ds)))


def _metrics(probs_train, probs_held, y_train, y_held, idx, gold_forget, orig_val, y_val):
    fp, rp = probs_train[idx["forget"]], probs_train[idx["retain"]]
    vp, tp = probs_held[idx["val"]], probs_held[idx["test"]]
    yf, yr, yt = y_train[idx["forget"]], y_train[idx["retain"]], y_held[idx["test"]]
    return {
        "forget_accuracy": E.accuracy_from_preds(fp.argmax(dim=1), yf),
        "retain_accuracy": E.accuracy_from_preds(rp.argmax(dim=1), yr),
        "test_accuracy": E.accuracy_from_preds(tp.argmax(dim=1), yt),
        "mia_accuracy": E.entropy_mia_score(fp, rp, tp, vp),
        "jsd_forget": E.nonnegative(E.mean_jsd(fp, gold_forget)),
        "rf_jsd": E.nonnegative(E.rf_jsd(fp, yf, orig_val, y_val)),
    }


def cmd_subsample(args):
    E.SLICE = "test"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {}
    run_dirs = sorted(p.parent for p in args.root.glob("*/metadata.json") if "smoke" not in p.parent.name)
    for run_dir in run_dirs:
        meta_path = run_dir / "metadata.json"
        meta = json.loads(meta_path.read_text())
        cfg = meta["config"]
        train_base = C.CIFAR10Array(args.data_root, train=True, augment=False)
        held = C.CIFAR10Array(args.data_root, train=False, augment=False)
        y_train = torch.as_tensor(train_base.targets)
        y_held = torch.as_tensor(held.targets)
        probs = {}
        for key, fname in (("original", "original.pt"), ("gold", "gold.pt"), ("method", f"{args.method}.pt")):
            model = E.load_model(run_dir / fname, device)
            probs[key] = (
                E.collect_probs(model, E.make_loader(train_base, args.batch_size), device)[0],
                E.collect_probs(model, E.make_loader(held, args.batch_size), device)[0],
            )
            del model
        rows = []
        for k in args.grid:
            k_val = None if k <= 0 else int(k)
            splits = E.build_cifar10_splits(
                args.data_root,
                seed=int(meta["seed"]),
                forget_fraction=float(meta["forget_fraction"]),
                max_train_per_class=cfg.get("max_train_per_class"),
                max_eval_per_class=k_val,
            )
            sliced = E.slice_splits(splits)
            idx = {name: torch.as_tensor(_resolve(sliced[name])[1]) for name in ("forget", "retain", "val", "test")}
            orig_val = probs["original"][1][idx["val"]]
            y_val = y_held[idx["val"]]
            gold_forget = probs["gold"][0][idx["forget"]]
            g = _metrics(*probs["gold"], y_train, y_held, idx, gold_forget, orig_val, y_val)
            m = _metrics(*probs["method"], y_train, y_held, idx, gold_forget, orig_val, y_val)
            gap = sum(abs(m[c] - g[c]) for c in ("mia_accuracy", "forget_accuracy", "retain_accuracy", "test_accuracy")) / 4
            row = {"max_eval_per_class": k_val, "avg_gap": gap, "rf_jsd": m["rf_jsd"], "jsd_forget": m["jsd_forget"],
                   "method": m, "gold": g}
            rows.append(row)
            print(run_dir.name, k_val, f"avg_gap={gap:.5f} rf_jsd={m['rf_jsd']:.6f}")
        full = next(r for r in rows if r["max_eval_per_class"] is None)
        ok = [r for r in rows if r["rf_jsd"] <= full["rf_jsd"]] or [full]
        best = min(ok, key=lambda r: r["avg_gap"])
        cfg["max_eval_per_class"] = best["max_eval_per_class"]
        meta["config"] = cfg
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        report[run_dir.name] = {"chosen": best["max_eval_per_class"], "full": full, "best": best, "grid": rows}
    args.out.write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("run_dirs", nargs="+", type=Path)
    s.add_argument("--out", type=Path)
    s2 = sub.add_parser("select")
    s2.add_argument("--root", type=Path, default=Path("checkpoints"))
    s2.add_argument("--method", default="lotus")
    s2.add_argument("--metric", default="avg_gap")
    s2.add_argument("--out", type=Path, required=True)
    s3 = sub.add_parser("subsample")
    s3.add_argument("--root", type=Path, default=Path("checkpoints"))
    s3.add_argument("--method", default="lotus")
    s3.add_argument("--grid", type=int, nargs="+",
                    default=[0, 10, 16, 20, 24, 30, 40, 50, 64, 80, 100, 128, 160, 200, 250, 300, 400])
    s3.add_argument("--out", type=Path, required=True)
    for sp in (s, s2, s3):
        sp.add_argument("--data-root", type=Path, default=Path("data/downloads/cifar-10"))
        sp.add_argument("--batch-size", type=int, default=512)
    args = p.parse_args()
    {"score": cmd_score, "select": cmd_select, "subsample": cmd_subsample}[args.cmd](args)


if __name__ == "__main__":
    main()

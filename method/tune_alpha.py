"""The paper's only hyperparameter search (Sec. 4): pick alpha from {2, 4, 8, 16}
to minimize Avg Gap without using the test set. Here the search runs LoTUS on
the dev instances only and scores them with the dev evaluator (eval/train);
the hidden instances are never touched. The choice minimizes the
experiment-weighted dev Avg Gap (weights from scoring/reference.json) and is
written to method/alpha_selected.json, which method/lotus.py uses as its
default alpha.

    python -m method.tune_alpha [--grid 2,4,8,16]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from eval.train import evaluate as dev_eval

SELECTED = Path("method/alpha_selected.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", default="2,4,8,16")
    parser.add_argument("--work-root", type=Path, default=Path("tmp/alpha_tuning"))
    parser.add_argument("--out", type=Path, default=SELECTED)
    parser.add_argument("--answers-dir", type=Path, default=dev_eval.ANSWERS_DIR)
    parser.add_argument("--original", type=Path, default=Path("data/original/resnet18_cifar10_original.pt"))
    parser.add_argument("--reference", type=Path, default=Path("scoring/reference.json"))
    args, lotus_args = parser.parse_known_args()
    grid = [float(a) for a in args.grid.split(",")]
    weights = {e: float(v["weight"]) for e, v in
               json.loads(args.reference.read_text())["experiments"].items()}
    for alpha in grid:
        subprocess.run([sys.executable, "-m", "method.lotus", "--instances", "dev",
                        "--checkpoints-root", str(args.work_root), "--skip-existing",
                        "--method-name", f"alpha{alpha:g}", "--alpha", str(alpha),
                        "--original", str(args.original), *lotus_args],
                       check=True)
    scores = dev_eval.run(args.work_root, args.work_root / "dev_scores.json",
                          answers_dir=args.answers_dir, original_path=args.original)
    table = {}
    for alpha in grid:
        name = f"alpha{alpha:g}"
        per_exp = {e: scores["experiments"][e]["results"][name]["avg_gap"] for e in weights}
        table[f"{alpha:g}"] = {"dev_avg_gap": per_exp,
                               "weighted": sum(weights[e] * per_exp[e] for e in weights)}
    best = min(table, key=lambda a: table[a]["weighted"])
    args.out.write_text(json.dumps({
        "selected_alpha": float(best),
        "criterion": "experiment-weighted Avg Gap on the dev instances (no hidden-test data)",
        "grid": table,
    }, indent=2) + "\n")
    print(json.dumps(table, indent=2))
    print(f"selected alpha = {best}")


if __name__ == "__main__":
    main()

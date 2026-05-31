"""Aggregate reproduced score files from repeated runs.

The evaluator writes one `scores.json` per run. This helper keeps the public
score contract unchanged while allowing the final reproduction artifact to
report the mean over multiple completed seeds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score_files", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("scoring/scores.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    loaded = [json.loads(path.read_text()) for path in args.score_files]
    experiments: dict[str, dict] = {}

    for exp_name in loaded[0]["experiments"]:
        methods = loaded[0]["experiments"][exp_name]["results"]
        experiments[exp_name] = {"results": {}}
        for method_name in methods:
            metrics = methods[method_name]
            experiments[exp_name]["results"][method_name] = {}
            for metric_name in metrics:
                values = [
                    run["experiments"][exp_name]["results"][method_name][metric_name]
                    for run in loaded
                ]
                experiments[exp_name]["results"][method_name][metric_name] = sum(values) / len(values)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"experiments": experiments}, indent=2) + "\n")


if __name__ == "__main__":
    main()

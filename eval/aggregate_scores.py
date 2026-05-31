"""Aggregate reproduced score files from repeated runs.

The evaluator writes one `scores.json` per run. This helper keeps the public
score contract unchanged while allowing the final reproduction artifact to
report the mean over repeated seeds and the union of distinct experiments.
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
    buckets: dict[str, dict[str, dict[str, list[float]]]] = {}

    for run in loaded:
        for exp_name, experiment in run["experiments"].items():
            exp_bucket = buckets.setdefault(exp_name, {})
            for method_name, metrics in experiment["results"].items():
                method_bucket = exp_bucket.setdefault(method_name, {})
                for metric_name, value in metrics.items():
                    method_bucket.setdefault(metric_name, []).append(float(value))

    experiments = {"experiments": {}}
    for exp_name in sorted(buckets):
        experiments["experiments"][exp_name] = {"results": {}}
        for method_name in sorted(buckets[exp_name]):
            experiments["experiments"][exp_name]["results"][method_name] = {}
            for metric_name in sorted(buckets[exp_name][method_name]):
                values = buckets[exp_name][method_name][metric_name]
                experiments["experiments"][exp_name]["results"][method_name][metric_name] = (
                    sum(values) / len(values)
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(experiments, indent=2) + "\n")


if __name__ == "__main__":
    main()

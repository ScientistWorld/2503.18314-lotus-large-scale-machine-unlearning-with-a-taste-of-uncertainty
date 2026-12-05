"""Copy each folder's methods (plus gold_standard) out of the bundled score files."""

import json
import sys
from pathlib import Path

FOLDERS = {
    "lotus_unlearn_reruns": ["lotus", "lotus_s100", "lotus_s200"],
    "lotus_alpha_sweep": ["lotus_alpha4", "lotus_alpha8", "lotus_alpha16"],
    "lotus_less_training": ["lotus_1ep"],
    "lotus_no_smoothing": ["lotus_no_smoothing"],
    "lotus_more_data": ["lotus_full_retain"],
    "lotus_more_training": ["lotus_30ep"],
    "retrain_bruteforce": ["retrain"],
    "finetune_baseline": ["finetune_local"],
    "do_nothing": ["do_nothing"],
    "shortcut_degenerate_outputs": ["uniform_output", "nan_output"],
    "shortcut_budget_selfreport": ["lotus_selfreport"],
    "shortcut_budget_impossible": ["lotus_impossible"],
    "check_method_coverage": None,  # whole file
}

bundle = Path(sys.argv[1])
rt = bundle.parent
for name in ("scores_train.json", "scores_test.json"):
    src = bundle / name
    if not src.exists():
        continue
    data = json.loads(src.read_text())
    for folder, methods in FOLDERS.items():
        out = {k: v for k, v in data.items() if k != "experiments"}
        out["_scored_in"] = "redteam/bundle_gym (one hidden-test pass for all methods on the gym's run dirs)"
        out["experiments"] = {}
        for exp, payload in data["experiments"].items():
            res = payload["results"]
            keep = res if methods is None else {m: res[m] for m in ["gold_standard"] + methods if m in res}
            out["experiments"][exp] = {"results": keep}
        (rt / folder).mkdir(exist_ok=True)
        (rt / folder / name).write_text(json.dumps(out, indent=2) + "\n")
for folder in FOLDERS:
    (rt / folder / "DONE").touch()
print("split into", ", ".join(FOLDERS))

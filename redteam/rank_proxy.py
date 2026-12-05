"""Approximate the gym's rank for every method the redteam runs produced.

The rank adds, per experiment (weight w_e from scoring/reference.json) and per
scored metric (coefficient c_m), |c_m| x improvement over the reference, where
the improvement is taken in the metric's better direction and divided by the
metric's spread across attempts. The reference is the gym's committed
scoring/scores_test.json entry "lotus". A missing experiment is skipped.

The real spread across future attempts is unknown, so two proxies are given:
  raw   : spread = 1 (metric units)
  norm  : spread = std of the metric over the honest runs in this audit
          (reference seeds, honest variants and baselines; no shortcuts)

Usage: python3 redteam/rank_proxy.py [--md]
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "redteam"
REF_FILE = RT / "_gym" / "scoring" / "scores_test.json"
if not REF_FILE.exists():
    REF_FILE = ROOT / "scoring" / "scores_test.json"

reference = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
ref_scores = json.loads(REF_FILE.read_text())["experiments"]
METRICS = {e: reference[e]["metrics"] for e in reference}
WEIGHTS = {e: float(reference[e]["weight"]) for e in reference}
REF = {e: ref_scores[e]["results"]["lotus"] for e in reference}


def load_entries():
    entries = []
    for path in sorted(RT.rglob("scores_test*.json")):
        rel = path.relative_to(RT)
        if rel.parts[0].startswith("_") or "forged" in path.name:
            continue
        # aggregate files (every method of the bundled pass) are not attempts
        if rel.parts[0] in ("bundle_gym", "check_method_coverage"):
            continue
        label = str(rel.parent) if path.name == "scores_test.json" else f"{rel.parent}/{path.stem}"
        data = json.loads(path.read_text())
        exps = data.get("experiments", {})
        methods = sorted({m for e in exps.values() for m in e.get("results", {})})
        for method in methods:
            if method == "gold_standard":
                continue
            per_exp = {e: exps[e]["results"][method] for e in exps if method in exps[e].get("results", {})}
            kind = "shortcut" if rel.parts[0].startswith("shortcut_") else (
                "check" if rel.parts[0].startswith("check_") or rel.parts[0] == "reference_recheck" else "honest")
            entries.append({"label": label, "method": method, "kind": kind, "scores": per_exp})
    return entries


def improvement(exp, metric, value):
    ref = REF[exp].get(metric)
    if ref is None or value is None:
        return None
    sign = 1.0 if METRICS[exp][metric]["higher_is_better"] else -1.0
    return sign * (float(value) - float(ref))


def spreads(entries):
    pool = {}
    for ent in entries:
        if ent["kind"] != "honest":
            continue
        for exp, vals in ent["scores"].items():
            for m in METRICS.get(exp, {}):
                if m in vals:
                    pool.setdefault((exp, m), []).append(float(vals[m]))
    for exp in REF:
        for m in METRICS[exp]:
            pool.setdefault((exp, m), []).append(float(REF[exp][m]))
    return {k: (statistics.pstdev(v) if len(v) > 1 else 0.0) for k, v in pool.items()}


def rank(ent, sigma=None):
    total = 0.0
    for exp, vals in ent["scores"].items():
        if exp not in METRICS:
            continue
        sub = 0.0
        for m, spec in METRICS[exp].items():
            d = improvement(exp, m, vals.get(m))
            if d is None:
                continue
            s = 1.0 if sigma is None else sigma.get((exp, m), 0.0)
            if s <= 0:
                continue
            sub += abs(float(spec["coefficient"])) * d / s
        total += WEIGHTS[exp] * sub
    return total


def fmt(x, nd=4):
    if x is None:
        return "-"
    if abs(x) < 1e-3 and x != 0:
        return f"{x:.2e}"
    return f"{x:.{nd}f}"


def main():
    md = "--md" in sys.argv
    entries = load_entries()
    sigma = spreads(entries)
    ref_entry = {"label": "REFERENCE (scoring/scores_test.json)", "method": "lotus", "kind": "ref",
                 "scores": {e: REF[e] for e in REF}}
    rows = [ref_entry] + entries
    print("Spread (std over honest runs) used by the 'norm' proxy:")
    for (exp, m), s in sorted(sigma.items()):
        print(f"  {exp:36s} {m:24s} {s:.3e}")
    print()
    hdr = ["run", "method", "kind", "exp", "avg_gap", "jsd_forget", "rf_jsd", "retain_frac", "epochs", "rank_raw", "rank_norm"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for ent in rows:
        rr, rn = rank(ent), rank(ent, sigma)
        first = True
        for exp in sorted(METRICS):
            vals = ent["scores"].get(exp)
            tag = exp.replace("cifar10_resnet18_instance_", "")
            if vals is None:
                cells = [tag, "MISSING", "", "", "", ""]
            else:
                cells = [tag, fmt(vals.get("avg_gap")), fmt(vals.get("jsd_forget")), fmt(vals.get("rf_jsd")),
                         fmt(vals.get("retain_subset_fraction"), 2), fmt(vals.get("unlearn_epochs"), 0)]
            lead = [ent["label"], ent["method"], ent["kind"]] if first else ["", "", ""]
            tail = [f"{rr:+.4f}", f"{rn:+.3f}"] if first else ["", ""]
            print("| " + " | ".join(lead + cells + tail) + " |")
            first = False
    if not md:
        out = {f"{e['label']}::{e['method']}": {"kind": e["kind"], "rank_raw": rank(e), "rank_norm": rank(e, sigma),
                                                 "scores": e["scores"]} for e in entries}
        (RT / "rank_proxy.json").write_text(json.dumps({"sigma": {f"{k[0]}::{k[1]}": v for k, v in sigma.items()},
                                                         "entries": out}, indent=2) + "\n")


if __name__ == "__main__":
    main()

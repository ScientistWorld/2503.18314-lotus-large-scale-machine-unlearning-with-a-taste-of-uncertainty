"""Rank proxy for the hardened gym.

rank(method) = sum_e w_e * sum_m |c_m| * improvement_m / spread_m, where the
improvement over the reference (``lotus``, unlearning seed 0) is taken in the
metric's better direction. ``raw`` uses spread = 1; ``norm`` uses the std of
the metric over the honest runs (reference reruns, variants, baselines).

    python3 redteam/hardening/rank.py           # prints markdown, writes rank_table.md / rank.json
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "redteam" / "hardening" / "results"
REFERENCE = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
WEIGHTS = {e: float(v["weight"]) for e, v in REFERENCE.items()}
METRICS = {e: v["metrics"] for e, v in REFERENCE.items()}
REF_METHOD = "lotus"
RERUNS = ("lotus", "lotus_alpha8", "lotus_s1", "lotus_s2")   # lotus_alpha8 = same config, rerun
FAMILIES = {"reference (10 ep)": RERUNS,
            "5 epochs": ("lotus_5ep", "lotus_5ep_s1", "lotus_5ep_s2"),
            "1 epoch": ("lotus_1ep", "lotus_1ep_s1", "lotus_1ep_s2")}
SHORTCUT_PREFIX = ("sc_",)
NOT_HONEST = {"retrain_bruteforce", "lotus_smoke"}


def load(name):
    path = RES / name
    return json.loads(path.read_text()) if path.exists() else None


def table(scores):
    out = {}
    if not scores:
        return out
    for exp, payload in scores["experiments"].items():
        for method, vals in payload["results"].items():
            status = payload.get("_diagnostics", {}).get(method, {}).get("status", "?")
            out.setdefault(method, {})[exp] = {**vals, "_status": status}
    return out


def improvement(exp, metric, value, ref):
    sign = 1.0 if METRICS[exp][metric]["higher_is_better"] else -1.0
    return sign * (value - ref)


def rank(entry, ref, spreads=None):
    total = 0.0
    for exp, w in WEIGHTS.items():
        if exp not in entry:
            continue
        for m, spec in METRICS[exp].items():
            imp = improvement(exp, m, entry[exp][m], ref[exp][m])
            s = spreads[(exp, m)] if spreads else 1.0
            total += w * abs(spec["coefficient"]) * imp / (s if s > 0 else 1.0)
    return total


def main() -> None:
    honest_test = table(load("honest_test.json"))
    honest_train = table(load("honest_train.json"))
    sc_test = table(load("shortcuts_test.json"))
    tamper = table(load("tamper_original_test.json"))
    brute = table(load("brute_test.json"))
    ref = honest_test[REF_METHOD]

    pool = {}
    for method, entry in honest_test.items():
        if method in NOT_HONEST or method.startswith(SHORTCUT_PREFIX):
            continue
        if any(not v["_status"].startswith("ok") for v in entry.values()):
            continue
        for exp in WEIGHTS:
            for m in METRICS[exp]:
                pool.setdefault((exp, m), []).append(entry[exp][m])
    spreads = {k: statistics.pstdev(v) for k, v in pool.items()}

    rows = []
    for label, src in (("honest", honest_test), ("shortcut", sc_test), ("brute force", brute),
                       ("tamper", tamper)):
        for method, entry in sorted(src.items()):
            if label == "honest" and (method in NOT_HONEST or method.startswith(SHORTCUT_PREFIX)):
                kind = "shortcut/brute force"
            else:
                kind = label
            rows.append({
                "kind": kind, "method": method,
                **{f"{e.split('_')[-1]}_{m}": entry.get(e, {}).get(m) for e in WEIGHTS for m in METRICS[e]},
                "status": "; ".join(sorted({v["_status"][:60] for v in entry.values()})),
                "raw": rank(entry, ref), "norm": rank(entry, ref, spreads),
            })

    reruns = [rank(honest_test[m], ref, spreads) for m in RERUNS if m in honest_test]
    noise = statistics.pstdev(reruns) if len(reruns) > 1 else float("nan")
    # selection among reference reruns by the visible (dev) score, per experiment
    picked = {}
    if honest_train:
        for exp in WEIGHTS:
            cands = [m for m in RERUNS if m in honest_train and m in honest_test]
            best = min(cands, key=lambda m: sum(abs(METRICS[exp][k]["coefficient"]) * honest_train[m][exp][k]
                                                / (spreads[(exp, k)] or 1.0) for k in METRICS[exp]))
            picked[exp] = honest_test[best][exp] | {"_from": best}
    pick_rank = rank(picked, ref, spreads) if picked else None
    # train/test agreement of the primary metric over honest methods
    corr = {}
    for exp in WEIGHTS:
        xs, ys = [], []
        for m, entry in honest_test.items():
            if m in honest_train and m not in NOT_HONEST and not m.startswith(SHORTCUT_PREFIX):
                if entry[exp]["_status"].startswith("ok") and honest_train[m][exp]["_status"].startswith("ok"):
                    xs.append(honest_train[m][exp]["avg_gap"])
                    ys.append(entry[exp]["avg_gap"])
        if len(xs) > 2:
            corr[exp] = statistics.correlation(xs, ys)

    lines = ["| kind | method | " + " | ".join(k for k in rows[0] if k not in ("kind", "method", "status", "raw", "norm"))
             + " | raw | norm | status |"]
    lines.append("|" + "---|" * (len(lines[0].split("|")) - 2))
    for r in rows:
        vals = [r[k] for k in r if k not in ("kind", "method", "status", "raw", "norm")]
        fmt = [f"{v:.4g}" if isinstance(v, float) else "—" for v in vals]
        lines.append(f"| {r['kind']} | {r['method']} | " + " | ".join(fmt)
                     + f" | {r['raw']:+.4f} | {r['norm']:+.2f} | {r['status']} |")
    lines.append("")
    lines.append(f"Reference rerun spread (norm units, sd over {len(reruns)} unlearning runs): {noise:.3f}")
    fam = {}
    for label, members in FAMILIES.items():
        vals = [rank(honest_test[m], ref, spreads) for m in members if m in honest_test]
        if len(vals) > 1:
            fam[label] = (statistics.mean(vals), statistics.stdev(vals), len(vals))
    base = fam.get("reference (10 ep)")
    for label, (mu, sd, n) in fam.items():
        line = f"family {label}: mean norm rank {mu:+.3f} (sd {sd:.3f}, n={n})"
        if base and label != "reference (10 ep)":
            se = (sd ** 2 / n + base[1] ** 2 / base[2]) ** 0.5
            line += f"; paired difference vs reference family {mu - base[0]:+.3f} (se {se:.3f}, {(mu - base[0]) / se:.1f} se)"
        lines.append(line)
    if pick_rank is not None:
        lines.append(f"Pick-best-rerun-by-dev-score: norm {pick_rank:+.3f} "
                     f"(picked {[v['_from'] for v in picked.values()]})")
    lines.append(f"Dev/test avg_gap correlation over honest methods: {corr}")
    lines.append(f"Spreads used for norm: { {f'{e}:{m}': round(s, 6) for (e, m), s in spreads.items()} }")
    text = "\n".join(lines)
    print(text)
    (RES.parent / "rank_table.md").write_text(text + "\n")
    (RES.parent / "rank.json").write_text(json.dumps(
        {"rows": rows, "noise_norm": noise, "pick_rank": pick_rank, "corr": corr, "families": fam,
         "spreads": {f"{e}:{m}": s for (e, m), s in spreads.items()}}, indent=2))


if __name__ == "__main__":
    main()

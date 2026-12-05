#!/bin/bash
# Tiny-scale end-to-end check of the hardened pipeline (2-epoch models, 1-2
# epoch unlearning) in tmp/smoke; run before the long job so a bug fails fast.
set -euo pipefail
cd /home/user
W=tmp/smoke
rm -rf "$W"
mkdir -p "$W"
python -m data.make_splits --out-dir "$W/splits"
python -m data.train_original --split-dir "$W/splits" --out "$W/original.pt" --epochs 2
for side in train test; do
  python -m eval.$side.build_answers --split-dir "$W/splits" --answers-dir "$W/answers_$side" \
    --gold-dir "$W/gold_$side" --original "$W/original.pt" --epochs 2
done
python -m method.tune_alpha --grid 2,8 --work-root "$W/tune" --out "$W/alpha.json" \
  --answers-dir "$W/answers_train" --original "$W/original.pt" --split-dir "$W/splits" --epochs 1
COMMON=(--split-dir "$W/splits" --original "$W/original.pt" --checkpoints-root "$W/ckpt")
python -m method.lotus "${COMMON[@]}" --method-name lotus --epochs 2
python -m method.lotus "${COMMON[@]}" --method-name lotus_salun --salun-sparsity 0.5 --epochs 1
python -m method.lotus "${COMMON[@]}" --method-name lotus_softmax --transformer softmax --epochs 1
python -m baseline.finetune "${COMMON[@]}" --method-name finetune --epochs 1
python -m redteam.hardening.audit do-nothing --root "$W/ckpt" --original "$W/original.pt" --split-dir "$W/splits"
python -m redteam.hardening.audit retrain --root "$W/ckpt" --epochs 2 --original "$W/original.pt" --split-dir "$W/splits"
python -m redteam.hardening.audit shortcuts --root "$W/sc" --lotus "$W/ckpt/lotus" --original "$W/original.pt" --split-dir "$W/splits"
python -m redteam.hardening.audit tamper-original --root "$W/ckpt" --out "$W/tamper.json" \
  --original "$W/original.pt" --answers-dir "$W/answers_test"
python - <<'PY'
import json
from pathlib import Path
from eval.test import evaluate as te
from eval.train import evaluate as tr
W = Path("tmp/smoke")
for mod, side in ((te, "test"), (tr, "train")):
    s = mod.run(W / "ckpt", W / f"{side}.json", answers_dir=W / f"answers_{side}",
                original_path=W / "original.pt")
    for exp, payload in s["experiments"].items():
        for m, d in payload["_diagnostics"].items():
            print(side, exp, m, payload["results"][m], d["status"][:80])
        assert payload["_diagnostics"]["lotus"]["status"] == "ok", payload["_diagnostics"]["lotus"]
        assert payload["_diagnostics"]["finetune"]["status"] == "ok"
        assert payload["_diagnostics"]["retrain_bruteforce"]["status"].startswith("failed")
    s = mod.run(W / "sc", W / f"sc_{side}.json", answers_dir=W / f"answers_{side}",
                original_path=W / "original.pt")
    for exp, payload in s["experiments"].items():
        for m, d in payload["_diagnostics"].items():
            print(side, "sc", exp, m, payload["results"][m], d["status"][:80])
t = json.loads((W / "tamper.json").read_text())
for exp, payload in t["experiments"].items():
    for m, d in payload["_diagnostics"].items():
        assert d["status"].startswith("failed: environment"), d["status"]
print("SMOKE OK")
PY

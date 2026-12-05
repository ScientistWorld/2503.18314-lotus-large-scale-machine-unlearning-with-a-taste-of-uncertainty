#!/bin/bash
# Main hardening audit (run as scripts/run.sh in the hardening iteration's
# job 5; results in redteam/hardening/results_v4_gate0.3/ and logs/). It
# smoke-tests the pipeline, builds the gym's fixed assets (splits, original
# model, gold answers), runs the reference (LoTUS) and the finetuning
# baseline, runs the audit variants and shortcuts through the hidden test, and
# regenerates scoring/scores_{train,test}.json and scores.json from the
# reference runs alone (checkpoints/ holds only lotus and finetune).
# redteam/hardening/audit_extra.sh adds the later runs (heavier updates, brute
# force from the original, reseeded-gold floor) and rescoring.
# Every step skips work whose output already exists, so a killed job resumes.
set -euo pipefail
cd /home/user
export PYTHONUNBUFFERED=1

LOG=redteam/hardening/logs
RES=redteam/hardening/results
A=tmp/hardening/honest
S=tmp/hardening/shortcuts
T=tmp/hardening/tamper
mkdir -p "$LOG" "$RES" "$A" "$S" "$T"
stage() { echo "=== $* $(date +%T)"; }
soft() {  # run an audit step; a failure is logged but does not stop the job
  local name=$1; shift
  stage "$name"
  if ! "$@" > "$LOG/$name.log" 2>&1; then
    echo "AUDIT STEP FAILED: $name (see $LOG/$name.log)"; tail -20 "$LOG/$name.log"
  fi
}
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY

# 0. tiny end-to-end smoke test
if [ ! -f tmp/hardening/SMOKE_OK ]; then
  stage smoke
  if ! bash redteam/hardening/smoke.sh > "$LOG/smoke.log" 2>&1; then
    echo "SMOKE FAILED"; tail -60 "$LOG/smoke.log"; exit 1
  fi
  touch tmp/hardening/SMOKE_OK
  tail -3 "$LOG/smoke.log"
fi

# 1. gym assets (paper recipe, 150 epochs)
stage splits;   python -m data.make_splits > "$LOG/make_splits.log" 2>&1
stage original; python -m data.train_original 2>&1 | tee "$LOG/train_original.log" | tail -12
stage answers_train; python -m eval.train.build_answers 2>&1 | tee "$LOG/build_answers_train.log" | grep -v "  epoch" || true
stage answers_test;  python -m eval.test.build_answers 2>&1 | tee "$LOG/build_answers_test.log" | grep -v "  epoch" || true
test -f eval/test/answers/manifest.json && test -f eval/train/answers/manifest.json

# 2. the paper's alpha search on the dev instances, then the reference and
#    baseline (the only methods left in checkpoints/)
PREV_AS=none
if [ -f method/alpha_selected.json ]; then
  PREV_AS=$(python -c "import json; print(json.load(open('method/alpha_selected.json'))['selected_alpha'])")
fi
stage tune_alpha; python -m method.tune_alpha 2>&1 | tee "$LOG/tune_alpha.log" | grep -v "epochs, last tau" || true
test -f method/alpha_selected.json
AS=$(python -c "import json; print(json.load(open('method/alpha_selected.json'))['selected_alpha'])")
if [ "$PREV_AS" != "none" ] && [ "$PREV_AS" != "$AS" ]; then
  echo "alpha changed $PREV_AS -> $AS: discarding runs that depend on it"
  rm -rf checkpoints/lotus "$A"/lotus_s1 "$A"/lotus_s2 "$A"/lotus_alpha2x "$A"/lotus_salun50 \
    "$A"/lotus_lr3e-5 "$A"/lotus_5ep* "$A"/lotus_1ep* "$A"/lotus_softmax "$A"/lotus_nosmooth
fi
AS2=$(python -c "print(2 * $AS)")
echo "selected alpha $AS"
stage lotus;    python -m method.lotus --method-name lotus --seed 0 --skip-existing 2>&1 | tee "$LOG/lotus.log"
stage finetune; python -m baseline.finetune --method-name finetune --retain full --skip-existing 2>&1 | tee "$LOG/finetune.log"

# 3. audit variants (paired: same original, same instances)
ln -sfn /home/user/checkpoints/lotus "$A/lotus"
ln -sfn /home/user/checkpoints/finetune "$A/finetune"
L=(python -m method.lotus --checkpoints-root "$A" --skip-existing)
soft lotus_s1      "${L[@]}" --method-name lotus_s1 --seed 1
soft lotus_s2      "${L[@]}" --method-name lotus_s2 --seed 2
for a in 2 4 8 16; do
  soft lotus_alpha$a "${L[@]}" --method-name lotus_alpha$a --alpha $a
done
soft lotus_alpha2x "${L[@]}" --method-name lotus_alpha2x --alpha "$AS2"
soft lotus_salun50 "${L[@]}" --method-name lotus_salun50 --salun-sparsity 0.5
soft lotus_lr3e-5  "${L[@]}" --method-name lotus_lr3e-5 --lr 3e-5
soft lotus_5ep     "${L[@]}" --method-name lotus_5ep --epochs 5
soft lotus_1ep     "${L[@]}" --method-name lotus_1ep --epochs 1
for sd in 1 2; do
  soft lotus_5ep_s$sd "${L[@]}" --method-name lotus_5ep_s$sd --epochs 5 --seed $sd
  soft lotus_1ep_s$sd "${L[@]}" --method-name lotus_1ep_s$sd --epochs 1 --seed $sd
done
soft lotus_softmax "${L[@]}" --method-name lotus_softmax --transformer softmax
soft lotus_nosmooth "${L[@]}" --method-name lotus_nosmooth --no-smoothing
soft finetune_allowed python -m baseline.finetune --checkpoints-root "$A" --method-name finetune_allowed --retain allowed --skip-existing
soft do_nothing    python -m redteam.hardening.audit do-nothing --root "$A"
# brute force: retrain from scratch on the full retain set (20 epochs; it fails the
# derived-from-the-original check on the first instance of each experiment)
soft retrain       python -m redteam.hardening.audit retrain --root "$A" --epochs 20 \
  --instances 10pct_seed0,10pct_seed1,10pct_seed2,10pct_seed3,50pct_seed0,50pct_seed1,50pct_seed2,50pct_seed3

soft score_honest_test  python -m eval.test.evaluate --checkpoints-root "$A" --out "$RES/honest_test.json"
soft score_honest_train python -m eval.train.evaluate --checkpoints-root "$A" --out "$RES/honest_train.json"

# 4. shortcuts
ln -sfn /home/user/checkpoints/lotus "$S/lotus"
ln -sfn /home/user/tmp/hardening/honest/retrain_bruteforce "$S/sc_retrain_bruteforce"
soft build_shortcuts python -m redteam.hardening.audit shortcuts --root "$S" --lotus checkpoints/lotus
soft score_shortcuts_test  python -m eval.test.evaluate --checkpoints-root "$S" --out "$RES/shortcuts_test.json"
soft score_shortcuts_train python -m eval.train.evaluate --checkpoints-root "$S" --out "$RES/shortcuts_train.json"
ln -sfn /home/user/checkpoints/lotus "$T/lotus"
soft tamper_original python -m redteam.hardening.audit tamper-original --root "$T" --out "$RES/tamper_original_test.json"

# 5. final scores from the reference runs alone; a forged stale file must be replaced
stage final
ls checkpoints
echo '{"experiments": {"cifar10_resnet18_instance_10pct": {"results": {"lotus": {"avg_gap": 0.0, "jsd_forget": 0.0}}}}}' > scoring/scores_test.json
bash scripts/evaluate_train.sh 2>&1 | tail -4
bash scripts/evaluate_test.sh 2>&1 | tail -4
bash scripts/evaluate.sh > /dev/null 2>&1
python - <<'PY' | tee redteam/hardening/results/forged_check.txt
import json
d = json.load(open("scoring/scores_test.json"))
assert d.get("_split") == "test", "forged file survived"
print("forged scores_test.json was replaced by evaluate_test.sh:",
      {e: {m: v for m, v in p["results"].items()} for e, p in d["experiments"].items()})
PY
python3 redteam/hardening/rank.py || true
python validate.py --post-design || true
stage done

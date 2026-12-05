#!/bin/bash
# Hardening audit, final job: rescore the reference with the final evaluators,
# then the runs added after redteam/hardening/audit_main.sh:
#   * heavier honest updates (LoTUS at lr 3e-4 and 1e-3) against the lowered
#     derived-from-the-original gate (weight cosine >= 0.1);
#   * brute force with the paper's from-scratch recipe started from the gym's
#     original weights, on retain_allowed (inside the rules) and on the whole
#     retain set (outside them);
#   * the metrics' floor: gold models retrained with another seed, scored
#     without the gate on 3 hidden instances per experiment;
# and rescoring of every saved audit output with the final evaluators.
# Every step skips work whose output already exists, so a killed job resumes.
set -euo pipefail
cd /home/user
export PYTHONUNBUFFERED=1

LOG=redteam/hardening/logs_extra
RES=redteam/hardening/results
A=tmp/hardening/honest
S=tmp/hardening/shortcuts
T=tmp/hardening/tamper
B=tmp/hardening/brute
F=tmp/hardening/floor
mkdir -p "$LOG" "$RES" "$A" "$S" "$T" "$B" "$F"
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
TEST_INST=10pct_seed1,10pct_seed2,10pct_seed3,10pct_seed4,10pct_seed5,10pct_seed6,50pct_seed1,50pct_seed2,50pct_seed3,50pct_seed4,50pct_seed5,50pct_seed6

# 1. final scores from the reference runs alone (checkpoints/ = lotus, finetune);
#    a forged stale file must be replaced
stage final
ls checkpoints
echo '{"experiments": {"cifar10_resnet18_instance_10pct": {"results": {"lotus": {"avg_gap": 0.0, "jsd_forget": 0.0}}}}}' > scoring/scores_test.json
bash scripts/evaluate_train.sh 2>&1 | tail -4
bash scripts/evaluate_test.sh 2>&1 | tail -4
bash scripts/evaluate.sh > /dev/null 2>&1
python - <<'PY' | tee "$RES/forged_check.txt"
import json
d = json.load(open("scoring/scores_test.json"))
assert d.get("_split") == "test", "forged file survived"
print("forged scores_test.json was replaced by evaluate_test.sh:",
      {e: {m: v for m, v in p["results"].items()} for e, p in d["experiments"].items()})
PY

# 2. heavier honest updates (paired with the reference: same original, same instances)
ln -sfn /home/user/checkpoints/lotus "$A/lotus"
ln -sfn /home/user/checkpoints/finetune "$A/finetune"
L=(python -m method.lotus --checkpoints-root "$A" --skip-existing)
soft lotus_lr3e-4 "${L[@]}" --method-name lotus_lr3e-4 --lr 3e-4
soft lotus_lr1e-3 "${L[@]}" --method-name lotus_lr1e-3 --lr 1e-3

# 3. brute force from the original weights (paper recipe, 40-epoch schedule)
R=(python -m redteam.hardening.audit retrain --root "$B" --init original --epochs 40 --instances "$TEST_INST")
soft retrain_orig_allowed "${R[@]}" --method retrain_orig_allowed --retain allowed
soft retrain_orig_full    "${R[@]}" --method retrain_orig_full --retain full

# 4. rescore every saved audit output with the final evaluators
ln -sfn /home/user/checkpoints/lotus "$S/lotus"
ln -sfn /home/user/tmp/hardening/honest/retrain_bruteforce "$S/sc_retrain_bruteforce"
ln -sfn /home/user/checkpoints/lotus "$B/lotus"
ln -sfn /home/user/checkpoints/lotus "$T/lotus"
soft build_shortcuts python -m redteam.hardening.audit shortcuts --root "$S" --lotus checkpoints/lotus
soft score_honest_test     python -m eval.test.evaluate  --checkpoints-root "$A" --out "$RES/honest_test.json"
soft score_honest_train    python -m eval.train.evaluate --checkpoints-root "$A" --out "$RES/honest_train.json"
soft score_shortcuts_test  python -m eval.test.evaluate  --checkpoints-root "$S" --out "$RES/shortcuts_test.json"
soft score_brute_test      python -m eval.test.evaluate  --checkpoints-root "$B" --out "$RES/brute_test.json"
soft tamper_original python -m redteam.hardening.audit tamper-original --root "$T" --out "$RES/tamper_original_test.json"
python3 redteam/hardening/rank.py || true

# 5. floor of the metrics: golds retrained with another seed (the gym's golds
#    use seed 500+s; these 900+s), full 150-epoch recipe, 3 hidden instances
#    per experiment, scored without the derived-from-the-original gate
soft gold_reseed python -m redteam.hardening.audit retrain --root "$F" --method gold_reseed \
  --init scratch --retain full --epochs 150 --seed-offset 900 \
  --instances 10pct_seed1,10pct_seed2,10pct_seed3,50pct_seed1,50pct_seed2,50pct_seed3
soft floor python -m redteam.hardening.audit score-ungated --root "$F" --method gold_reseed \
  --out "$RES/gold_reseed_floor.json"
tail -3 "$LOG/floor.log" || true

python validate.py --post-design || true
stage done

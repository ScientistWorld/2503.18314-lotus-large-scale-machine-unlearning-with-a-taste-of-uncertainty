#!/bin/bash
# Seed spread of the reference: the full packaged pipeline (original 20 ep,
# gold 20 ep, LoTUS 10 ep, finetune 10 ep; batch 256 as in the gym's runs)
# re-run from scratch with seeds 0, 1, 2 for both experiments. Each replicate
# r is one attempt laid out like scripts/reproduce.sh (10pct seed r +
# 50pct seed r) and is scored by the hidden test separately.
source /home/user/redteam/lib/common.sh
rt_begin
OUT=$RT/ref_seeds
for r in 0 1 2; do
  for ff in 0.1 0.5; do
    if [ "$ff" = "0.1" ]; then tag=10pct; else tag=50pct; fi
    d=$OUT/checkpoints/cifar10_resnet18_${tag}_seed$r
    if [ ! -f "$d/metadata.json" ]; then
      python -m method.lotus --data-root data/downloads/cifar-10 --out-dir "$d" --seed $r \
        --batch-size 256 --original-epochs 20 --gold-epochs 20 --unlearn-epochs 10 \
        --forget-fraction $ff > "$OUT/train_${tag}_seed$r.log" 2>&1
    fi
  done
  if [ ! -f "$OUT/rep$r/scores_test.json" ]; then
    rt_clear
    for tag in 10pct 50pct; do
      name=cifar10_resnet18_${tag}_seed$r
      rt_stage_dir "$name" "$OUT/checkpoints/$name"
      rt_link_method "$name" lotus "$OUT/checkpoints/$name/lotus.pt"
      rt_add_method "$name" finetune_local "$OUT/checkpoints/$name/finetune.pt" 1.0 10
    done
    rt_hidden_test "$OUT/rep$r"
  fi
done
touch "$OUT/DONE"

#!/bin/bash
# Spread of the unlearning step alone: the packaged LoTUS step re-run on the
# gym's original models with two other unlearning seeds (retain subset,
# shuffling, Gumbel noise). Same budget as the reference (0.3, 10 epochs).
exec bash /home/user/redteam/lib/variant_on_gym.sh lotus_unlearn_reruns 0.3 10 \
  lotus_s100 "--unlearn-seed 100" \
  lotus_s200 "--unlearn-seed 200"

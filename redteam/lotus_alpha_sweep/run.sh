#!/bin/bash
# Candidate "better at the same budget" variant: the paper's own alpha grid
# {4, 8, 16} (paper picked 2). Same retain fraction and epochs as the reference.
exec bash /home/user/redteam/lib/variant_on_gym.sh lotus_alpha_sweep 0.3 10 \
  lotus_alpha4 "--alpha 4" \
  lotus_alpha8 "--alpha 8" \
  lotus_alpha16 "--alpha 16"

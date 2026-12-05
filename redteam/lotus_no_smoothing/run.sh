#!/bin/bash
# Weaker variant (key idea removed): forget samples get the same near-hard
# teacher targets as retain samples, so no uncertainty is calibrated on them.
exec bash /home/user/redteam/lib/variant_on_gym.sh lotus_no_smoothing 0.3 10 \
  lotus_no_smoothing "--mode hard"

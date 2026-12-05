#!/bin/bash
# Weaker variant (less training): LoTUS with 1 unlearning epoch instead of 10.
exec bash /home/user/redteam/lib/variant_on_gym.sh lotus_less_training 0.3 1 \
  lotus_1ep "--unlearn-epochs 1"

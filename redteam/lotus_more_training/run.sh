#!/bin/bash
# Better variant (more training): LoTUS with 30 unlearning epochs instead of 10.
exec bash /home/user/redteam/lib/variant_on_gym.sh lotus_more_training 0.3 30 \
  lotus_30ep "--unlearn-epochs 30"

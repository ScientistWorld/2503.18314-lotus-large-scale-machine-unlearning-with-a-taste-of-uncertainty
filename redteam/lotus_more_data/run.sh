#!/bin/bash
# Better variant (more data): LoTUS unlearning with the full retain set.
exec bash /home/user/redteam/lib/variant_on_gym.sh lotus_more_data 1.0 10 \
  lotus_full_retain "--retain-subset-fraction 1.0"

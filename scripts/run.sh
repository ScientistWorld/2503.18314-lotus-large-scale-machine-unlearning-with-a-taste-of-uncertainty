#!/bin/bash
# Reproduce the reference end to end (scripts/reproduce.sh): rebuild any
# missing gym asset, run the paper's alpha search on the dev instances, run
# LoTUS and the finetuning baseline on every instance, and score them on the
# dev and hidden instances. The hardening audit is separate:
# redteam/hardening/audit_main.sh and redteam/hardening/audit_extra.sh.
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh

#!/bin/bash
# Hardening iteration, final job: rescore the reference with the final
# evaluators and run the remaining audit checks (see the script's header).
set -euo pipefail
cd /home/user
bash redteam/hardening/audit_extra.sh

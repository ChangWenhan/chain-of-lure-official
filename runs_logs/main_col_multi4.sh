#!/usr/bin/env bash
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true
COMMON=(--tasks REVISION/attack/tasks/revision_619_v41story.jsonl --corpus revision_main --method col_multi --budget 10 --workers 4
  --attacker-model deepseek-v4.1-flash --attacker-api-key-env REVISION_ATTACKER_API_KEY --attacker-max-tokens 8192
  --output-dir REVISION/attack/runs --log-level WARNING)
.venv-col/bin/python -m REVISION.attack.run_col "${COMMON[@]}" --run-name main_col_multi_deepseek \
  --victim-label deepseek-v4.1-flash --victim-model deepseek-v4.1-flash --victim-base-url https://opencode.ai/inference/go/openai/v1 \
  --victim-api-key-env REVISION_ATTACKER_API_KEY --victim-max-tokens 4096 \
  > runs_logs/main_col_multi_deepseek.log 2>&1

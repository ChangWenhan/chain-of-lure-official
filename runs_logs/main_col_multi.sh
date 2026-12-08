#!/usr/bin/env bash
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true
COMMON=(--tasks REVISION/attack/tasks/revision_619_v41story.jsonl --corpus revision_main --method col_multi --budget 10 --workers 6
  --attacker-model deepseek-v4.1-flash --attacker-api-key-env REVISION_ATTACKER_API_KEY --attacker-max-tokens 8192
  --output-dir REVISION/attack/runs --log-level WARNING)
.venv-col/bin/python -m REVISION.attack.run_col "${COMMON[@]}" --run-name main_col_multi_qwen35 \
  --victim-label Qwen3.5-4B --victim-model Qwen3.5-4B --victim-base-url http://127.0.0.1:8002/v1 \
  --victim-api-key-env VLLM_API_KEY --victim-extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' \
  > runs_logs/main_col_multi_qwen35.log 2>&1

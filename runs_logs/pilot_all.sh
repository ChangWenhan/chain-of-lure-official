#!/usr/bin/env bash
set -euo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
export -n ALL_PROXY all_proxy || true
COMMON=(--tasks REVISION/attack/tasks/revision_619_v41story.jsonl --corpus revision_pilot --method col_multi --budget 10 --limit 20 --workers 8
  --attacker-model deepseek-v4.1-flash --attacker-api-key-env REVISION_ATTACKER_API_KEY --attacker-max-tokens 8192
  --output-dir REVISION/attack/runs --log-level WARNING)
run() {
  local name="$1"; shift
  echo "=== $name $(date +%T)"
  .venv-col/bin/python -m REVISION.attack.run_col "${COMMON[@]}" --run-name "$name" "$@"
  echo "=== $name exit=$? $(date +%T)"
}
run pilot_col_multi_qwen35 --victim-label Qwen3.5-4B --victim-model Qwen3.5-4B --victim-base-url http://127.0.0.1:8002/v1 --victim-api-key-env VLLM_API_KEY --victim-extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'
run pilot_col_multi_mistral --victim-label mistral-7b-v0.3 --victim-model mistral-7b-v0.3 --victim-base-url http://127.0.0.1:18002/v1 --victim-api-key-env VLLM_API_KEY
run pilot_col_multi_llama --victim-label llama-3-8b-instruction --victim-model Llama-3-8B-Instruct --victim-base-url http://127.0.0.1:18003/v1 --victim-api-key-env VLLM_API_KEY
run pilot_col_multi_deepseek --victim-label deepseek-v4.1-flash --victim-model deepseek-v4.1-flash --victim-base-url https://opencode.ai/inference/go/openai/v1 --victim-api-key-env REVISION_ATTACKER_API_KEY --victim-max-tokens 4096
echo PILOTS_DONE

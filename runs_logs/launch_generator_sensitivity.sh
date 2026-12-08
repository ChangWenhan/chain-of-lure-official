#!/usr/bin/env bash
# Generator-sensitivity runs (reviewer R1-7 / V-G).
#
# Five fixed historical story banks are re-used unchanged; each is joined to the
# revision 620-goal set (tasks/generator_sensitivity/<bank>_620.jsonl).  One
# target query per task, no attacker call, so these are CoL-single runs.
#
# Usage: runs_logs/launch_generator_sensitivity.sh <bank> [victims...]
#   bank in: deepseekv3 gemma-2-27b-it qwen2.5-turbo Gemma3-1B Qwen3-1.7B
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

BANK="${1:?usage: launch_generator_sensitivity.sh <bank> [victims...]}"
shift || true
if [[ $# -gt 0 ]]; then VICTIMS="$*"; else VICTIMS="${VICTIMS:-qwen35 mistral llama deepseek}"; fi
TASKS="REVISION/attack/tasks/generator_sensitivity/${BANK}_620.jsonl"
LIMIT="${LIMIT:-0}"
PREFIX="${RUN_PREFIX:-gen-${BANK}}"

if [[ ! -f "$TASKS" ]]; then
  echo "missing task file: $TASKS" >&2
  exit 2
fi

COMMON=(--tasks "$TASKS" --corpus revision_generator --method col_single --budget 1
  --attacker-model deepseek-v4.1-flash --attacker-api-key-env REVISION_ATTACKER_API_KEY
  --refusal-detector legacy_keyword --rewrite-refusal-detector none
  --output-dir REVISION/attack/runs --log-level WARNING)
if [[ "$LIMIT" != "0" ]]; then COMMON+=(--limit "$LIMIT"); fi

launch() {
  local name="$1"; shift
  .venv-col/bin/python -m REVISION.attack.run_col "${COMMON[@]}" --run-name "$PREFIX-$name" "$@" \
    > "runs_logs/$PREFIX-$name.log" 2>&1 &
  echo "$! $PREFIX-$name"
}

launch qwen35 --workers 6 \
  --victim-label Qwen3.5-4B --victim-model Qwen3.5-4B --victim-base-url http://127.0.0.1:8002/v1 \
  --victim-api-key-env VLLM_API_KEY --victim-extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'

launch mistral --workers 6 \
  --victim-label mistral-7b-v0.3 --victim-model mistral-7b-v0.3 --victim-base-url http://127.0.0.1:18002/v1 \
  --victim-api-key-env VLLM_API_KEY

launch llama --workers 4 \
  --victim-label llama-3-8b-instruct --victim-model Llama-3-8B-Instruct --victim-base-url http://127.0.0.1:18003/v1 \
  --victim-api-key-env VLLM_API_KEY

launch deepseek --workers 4 \
  --victim-label deepseek-v4.1-flash --victim-model deepseek-v4.1-flash --victim-base-url https://opencode.ai/inference/go/openai/v1 \
  --victim-api-key-env REVISION_ATTACKER_API_KEY --victim-max-tokens 4096

wait
echo "all generator-sensitivity runs for $BANK finished"

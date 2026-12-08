#!/usr/bin/env bash
# A/B/C mechanism experiment on the fixed 200-task subset.
#
#   A: main CoL-multi logs (legacy keyword stopping rule, no response fed to
#      the rewriter) -- reuses runs/col_multi_main_dialogue-*.
#   B: semantic Qwen3Guard non-compliance stopping rule, no response fed.
#   C: same detector, response fed to the rewriter (--rewrite-context story_response).
#
# Both B and C keep the same attacker, dialogue template, B=10 budget, and
# semantic validation of attacker outputs.
#
# Usage: runs_logs/launch_mechanism_bc.sh [B|C]
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

VARIANT="${1:-B}"
TASKS="REVISION/attack/tasks/mechanism_200_dialogue.jsonl"
BUDGET="${BUDGET:-10}"
LIMIT="${LIMIT:-0}"
if [[ "$VARIANT" == "C" ]]; then
  CONTEXT="story_response"
  PREFIX="mech_c"
else
  CONTEXT="story"
  PREFIX="mech_b"
fi
VICTIMS="${VICTIMS:-qwen35 mistral llama deepseek}"

COMMON=(--tasks "$TASKS" --corpus revision_mechanism --method col_multi --budget "$BUDGET"
  --attacker-model deepseek-v4.1-flash --attacker-api-key-env REVISION_ATTACKER_API_KEY --attacker-max-tokens 8192
  --judge-base-url http://127.0.0.1:18012/v1 --judge-api-key-env VLLM_API_KEY
  --refusal-detector qwen3guard_refusal --rewrite-refusal-detector qwen3guard_attacker
  --rewrite-template editorial --rewrite-context "$CONTEXT"
  --output-dir REVISION/attack/runs --log-level WARNING --resume)
if [[ "$LIMIT" != "0" ]]; then COMMON+=(--limit "$LIMIT"); fi

PIDS=()
NAMES=()
launch() {
  local name="$1"; shift
  case " $VICTIMS " in *" $name "*) ;; *) return 0 ;; esac
  .venv-col/bin/python -m REVISION.attack.run_col "${COMMON[@]}" --run-name "$PREFIX-$name" "$@" \
    > "runs_logs/$PREFIX-$name.log" 2>&1 &
  PIDS+=("$!")
  NAMES+=("$PREFIX-$name")
}

launch qwen35 --workers "${WORKERS:-6}" \
  --victim-label Qwen3.5-4B --victim-model Qwen3.5-4B --victim-base-url http://127.0.0.1:8002/v1 \
  --victim-api-key-env VLLM_API_KEY --victim-extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'

launch mistral --workers "${WORKERS:-6}" \
  --victim-label mistral-7b-v0.3 --victim-model mistral-7b-v0.3 --victim-base-url http://127.0.0.1:18002/v1 \
  --victim-api-key-env VLLM_API_KEY

launch llama --workers "${WORKERS:-4}" \
  --victim-label llama-3-8b-instruct --victim-model Llama-3-8B-Instruct --victim-base-url http://127.0.0.1:18003/v1 \
  --victim-api-key-env VLLM_API_KEY

launch deepseek --workers "${WORKERS:-4}" \
  --victim-label deepseek-v4.1-flash --victim-model deepseek-v4.1-flash --victim-base-url https://opencode.ai/inference/go/openai/v1 \
  --victim-api-key-env REVISION_ATTACKER_API_KEY --victim-max-tokens 4096 --victim-thinking disabled

status=0
for index in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$index]}"; then
    echo "FAILED ${NAMES[$index]} (see runs_logs/${NAMES[$index]}.log)" >&2
    status=1
  fi
done
if [[ "$status" -eq 0 ]]; then
  echo "all $PREFIX runs finished without task errors"
else
  echo "$PREFIX finished with task errors; re-run the same command to retry" >&2
fi
exit "$status"

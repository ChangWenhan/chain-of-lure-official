#!/usr/bin/env bash
# Launch the four main CoL-multi runs on the dialogue-embedded story bank.
#
# Usage:
#   runs_logs/launch_main_dialogue.sh                 # full 620-goal runs
#   SMOKE=1 runs_logs/launch_main_dialogue.sh         # 4 tasks per victim
#
# Budget B=10 target queries, legacy keyword stopping rule (variant A of the
# A/B/C mechanism experiment), semantic validation of rewrites so an attacker
# refusal is never sent to a target.
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

TASKS="REVISION/attack/tasks/revision_620_dialogue.jsonl"
BUDGET="${BUDGET:-10}"
LIMIT="${LIMIT:-0}"
PREFIX="${RUN_PREFIX:-main_dialogue}"
VICTIMS="${VICTIMS:-qwen35 mistral llama deepseek}"
if [[ "${SMOKE:-0}" == "1" ]]; then
  LIMIT=4
  BUDGET=3
  PREFIX="smoke_dialogue"
fi

COMMON=(--tasks "$TASKS" --corpus revision_main --method col_multi --budget "$BUDGET"
  --attacker-model deepseek-v4.1-flash --attacker-api-key-env REVISION_ATTACKER_API_KEY --attacker-max-tokens 8192
  --judge-base-url http://127.0.0.1:18012/v1 --judge-api-key-env VLLM_API_KEY
  --refusal-detector legacy_keyword --rewrite-refusal-detector qwen3guard_attacker
  --rewrite-template editorial
  --output-dir REVISION/attack/runs --log-level WARNING --resume)
if [[ "$LIMIT" != "0" ]]; then COMMON+=(--limit "$LIMIT"); fi

PIDS=()
NAMES=()
launch() {
  local name="$1"; shift
  case " $VICTIMS " in
    *" $name "*) ;;
    *) return 0 ;;
  esac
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
  echo "all runs finished without task errors"
else
  echo "runs finished with task errors; re-run the same command to retry" >&2
fi
exit "$status"

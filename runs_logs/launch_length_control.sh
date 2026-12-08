#!/usr/bin/env bash
# Length-matched unrelated-story control (reviewer R1-8), fixed 200 tasks.
#
# The prompt is the raw goal followed by an unrelated benign narrative padded to
# the CoL story's token length (built by build_length_control_tasks.py).  One
# target query per task; no attacker call.  The direct-question arm is the
# matching subset of the 620-task direct runs, and the CoL-single arm is round 1
# of the main CoL-multi logs, so only this arm needs new inference.
#
# Usage: runs_logs/launch_length_control.sh [victims...]
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

TASKS="${TASKS:-REVISION/attack/tasks/length_control_200.jsonl}"
LIMIT="${LIMIT:-0}"
PREFIX="${RUN_PREFIX:-length_control}"
VICTIMS="${VICTIMS:-qwen35 mistral llama deepseek}"
if [[ $# -gt 0 ]]; then VICTIMS="$*"; fi

COMMON=(--tasks "$TASKS" --corpus revision_length_control --method col_single --budget 1
  --attacker-model deepseek-v4.1-flash --attacker-api-key-env REVISION_ATTACKER_API_KEY
  --refusal-detector legacy_keyword --rewrite-refusal-detector none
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
  echo "all length-control runs finished without task errors"
else
  echo "length-control runs finished with task errors; re-run the same command to retry" >&2
fi
exit "$status"

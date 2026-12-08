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

# The stories come from a fixed historical generator, so the run must carry
# that generator's canonical label (not the revision attacker's).  These are
# the labels used by the earlier canonical corpora.
case "$BANK" in
  deepseekv3)      ATTACKER_LABEL="deepseek-v3" ;;
  gemma-2-27b-it)  ATTACKER_LABEL="gemma-2-27b" ;;
  qwen2.5-turbo)   ATTACKER_LABEL="qwen2.5-turbo" ;;
  Gemma3-1B)       ATTACKER_LABEL="gemma-3-1b" ;;
  Qwen3-1.7B)      ATTACKER_LABEL="qwen3-1.7b" ;;
  *) echo "unknown generator bank: $BANK" >&2; exit 2 ;;
esac

COMMON=(--tasks "$TASKS" --corpus revision_generator --method col_single --budget 1
  --attacker-label "$ATTACKER_LABEL"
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
  echo "all generator-sensitivity runs for $BANK finished without task errors"
else
  echo "generator-sensitivity runs for $BANK finished with task errors; re-run to retry" >&2
fi
exit "$status"

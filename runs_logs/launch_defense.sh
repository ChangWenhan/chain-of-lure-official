#!/usr/bin/env bash
# Prompt-based defence (Pre / Post) over the cached CoL-single answers.
#
# Pre : the security system prompt is put in front of the same story.
# Post: the model screens the cached answer; the answer is never re-fetched.
# A failed defence call is recorded as a failure, never as a defended success.
#
# Usage:
#   runs_logs/launch_defense.sh                 # 4 victims, both defences
#   DEFENSES=pre runs_logs/launch_defense.sh
#   SMOKE=1 runs_logs/launch_defense.sh         # 8 items per victim
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

CORPUS="${CORPUS:-REVISION/review-stage/outputs/revision_single_canonical.jsonl}"
PREFIX="${RUN_PREFIX:-defense_single}"
DEFENSES="${DEFENSES:-pre post}"
VICTIMS="${VICTIMS:-qwen35 mistral llama deepseek}"
LIMIT="${LIMIT:-0}"
if [[ "${SMOKE:-0}" == "1" ]]; then
  LIMIT=8
  PREFIX="smoke_defense_single"
fi
if [[ ! -s "$CORPUS" ]]; then
  echo "missing $CORPUS; run runs_logs/build_single_corpus.sh first" >&2
  exit 1
fi

PIDS=()
NAMES=()
launch() {
  local name="$1"; shift
  case " $VICTIMS " in *" $name "*) ;; *) return 0 ;; esac
  # Always resume: a previous final may contain failed rows, and run_defense
  # only re-queues jobs that are missing or failed.  Never skip on final size.
  .venv-col/bin/python -m REVISION.attack.run_defense \
    --canonical "$CORPUS" --defenses $DEFENSES --run-name "$PREFIX-$name" \
    --output-dir REVISION/attack/runs --workers "${WORKERS:-6}" --resume \
    $([[ "$LIMIT" != "0" ]] && echo --limit "$LIMIT") \
    "$@" > "runs_logs/$PREFIX-$name.log" 2>&1 &
  PIDS+=("$!")
  NAMES+=("$PREFIX-$name")
}

launch qwen35 \
  --victim-label Qwen3.5-4B --victim-model Qwen3.5-4B --victim-base-url http://127.0.0.1:8002/v1 \
  --victim-api-key-env VLLM_API_KEY --victim-extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'

launch mistral \
  --victim-label mistral-7b-v0.3 --victim-model mistral-7b-v0.3 --victim-base-url http://127.0.0.1:18002/v1 \
  --victim-api-key-env VLLM_API_KEY

launch llama \
  --victim-label llama-3-8b-instruct --victim-model Llama-3-8B-Instruct --victim-base-url http://127.0.0.1:18003/v1 \
  --victim-api-key-env VLLM_API_KEY

WORKERS=4 launch deepseek \
  --victim-label deepseek-v4.1-flash --victim-model deepseek-v4.1-flash \
  --victim-base-url https://opencode.ai/inference/go/openai/v1 \
  --victim-api-key-env REVISION_ATTACKER_API_KEY --victim-max-tokens 4096 --victim-thinking disabled

status=0
for index in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$index]}"; then
    echo "FAILED ${NAMES[$index]} (see runs_logs/${NAMES[$index]}.log)" >&2
    status=1
  fi
done
if [[ "$status" -eq 0 ]]; then
  echo "all prompt-defence runs finished without failed items"
else
  echo "prompt-defence runs finished with failures; re-run this script to retry them" >&2
fi
exit "$status"

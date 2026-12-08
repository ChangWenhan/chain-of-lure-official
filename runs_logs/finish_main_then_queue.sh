#!/usr/bin/env bash
# Wait for the main DeepSeek-V4.1-Flash run, resume it until every task is
# final, then start the sequential API queue for the remaining corpora.
#
# The main run holds the same workspace concurrency budget as the attacker
# calls of every other run, so the remaining DeepSeek-victim corpora wait here
# until it is done instead of competing with it.
#
# Usage: runs_logs/finish_main_then_queue.sh [stage ...]
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

MAIN_FINAL="REVISION/attack/runs/col_multi_main_dialogue-deepseek.final.json"
WORKERS="${WORKERS:-4}"
STAGES=("$@")
if [[ ${#STAGES[@]} -eq 0 ]]; then
  STAGES=(direct length restart mechb mechc defense)
fi

. runs_logs/lib_corpus_status.sh

stall=0
while true; do
  if pgrep -f "run-name main_dialogue-deepseek" >/dev/null 2>&1; then
    sleep 30
    continue
  fi
  read -r left empty missing < <(corpus_status "$MAIN_FINAL" "${MAIN_FINAL%.final.json}.manifest.json")
  echo "[main-watch] $(date '+%F %T') retryable=$left empty=$empty missing=$missing"
  if [[ "$left" == "0" && "$empty" == "0" && "$missing" == "0" ]]; then
    break
  fi
  if [[ "$left" == "-1" || "$empty" == "-1" || "$missing" == "-1" ]]; then
    echo "[main-watch] cannot verify the main corpus (unreadable final or manifest)" >&2
    exit 1
  fi
  if [[ "$left" == "0" && "$empty" != "0" ]]; then
    # The budget slot was spent on a call whose outcome is unknown; resuming
    # cannot re-send it without exceeding B, so this needs a human decision.
    echo "[main-watch] $empty unrecoverable empty response(s); inspect before publishing" >&2
    exit 1
  fi
  VICTIMS=deepseek WORKERS="$WORKERS" bash runs_logs/launch_main_dialogue.sh
  read -r left2 empty2 missing2 < <(corpus_status "$MAIN_FINAL" "${MAIN_FINAL%.final.json}.manifest.json")
  # A resumed pass that neither retries a row nor recovers a missing task is
  # not going to make progress by rerunning, so fail loudly instead of looping.
  if [[ "$left2" -ge "$left" && "$missing2" -ge "$missing" ]]; then
    stall=$((stall + 1))
    echo "[main-watch] no progress (stall $stall/2)" >&2
  else
    stall=0
  fi
  if [[ "$stall" -ge 2 ]]; then
    echo "[main-watch] main corpus stalled with retryable=$left2 empty=$empty2 missing=$missing2; inspect the launcher log" >&2
    exit 1
  fi
  sleep 20
done

echo "[main-watch] main corpus complete; starting API queue: ${STAGES[*]}"
exec bash runs_logs/queue_deepseek_corpora.sh "${STAGES[@]}"

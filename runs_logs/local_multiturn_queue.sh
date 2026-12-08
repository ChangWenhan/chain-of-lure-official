#!/usr/bin/env bash
# Local-victim multi-turn queue: mechanism C, then Random Restart.
#
# These runs use a local vLLM victim but the same DeepSeek attacker as the main
# run, so they start only after the main DeepSeek corpus is complete.  Worker
# counts stay low: the shared API key also serves the API-victim queue that the
# main watcher starts at the same moment.
#
# Usage: runs_logs/local_multiturn_queue.sh [mechc] [restart]
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

WORKERS="${WORKERS:-2}"
MAX_PASSES="${MAX_PASSES:-6}"
RETRY_SLEEP="${RETRY_SLEEP:-120}"
MAIN_FINAL="${MAIN_FINAL:-REVISION/attack/runs/col_multi_main_dialogue-deepseek.final.json}"
STAGES=("$@")
if [[ ${#STAGES[@]} -eq 0 ]]; then
  STAGES=(mechc restart)
fi
. runs_logs/lib_corpus_status.sh

# The main run owns the shared API key until its last pass finishes.  Its
# watcher relaunches a resumable pass a few seconds after the previous one
# exits, so an absent process with recoverable rows is a gap between passes,
# not a finished corpus; keep polling until the corpus is complete.
MAIN_WAIT_TIMEOUT="${MAIN_WAIT_TIMEOUT:-21600}"
MAIN_POLL="${MAIN_POLL:-60}"
MAIN_PATTERN="${MAIN_PATTERN:-run-name main_dialogue-deepseek}"
main_deadline=$(( $(date +%s) + MAIN_WAIT_TIMEOUT ))
while true; do
  # Check the deadline before the liveness branch as well: a main process
  # that hangs instead of exiting would otherwise keep this loop asleep and
  # never reach the timeout.
  if [[ "$(date +%s)" -ge "$main_deadline" ]]; then
    echo "[local] gave up waiting for the main corpus after ${MAIN_WAIT_TIMEOUT}s" >&2
    exit 1
  fi
  if pgrep -f "$MAIN_PATTERN" >/dev/null 2>&1; then
    sleep "$MAIN_POLL"
    continue
  fi
  read -r left empty missing < <(
    corpus_status "$MAIN_FINAL" "${MAIN_FINAL%.final.json}.manifest.json")
  if [[ "$left" == "0" && "$empty" == "0" && "$missing" == "0" ]]; then
    break
  fi
  if [[ "$left" == "-1" || "$empty" == "-1" || "$missing" == "-1" ]]; then
    echo "[local] cannot verify the main corpus (unreadable final or manifest)" >&2
    exit 1
  fi
  if [[ "$left" == "0" && "$empty" != "0" ]]; then
    echo "[local] main has $empty unrecoverable empty response(s); refusing to start" >&2
    exit 1
  fi
  if [[ "$(date +%s)" -ge "$main_deadline" ]]; then
    echo "[local] main still incomplete after ${MAIN_WAIT_TIMEOUT}s (retryable=$left empty=$empty missing=$missing)" >&2
    exit 1
  fi
  echo "[local] main paused with retryable=$left missing=$missing; waiting for its watcher"
  sleep "$MAIN_POLL"
done

run_stage() { # <label> <final.json> <launcher...>
  local label="$1" final="$2" pass rc l e m
  shift 2
  for pass in $(seq 1 "$MAX_PASSES"); do
    echo "[local] $label pass=$pass"
    "$@"
    rc=$?
    read -r l e m < <(corpus_status "$final" "${final%.final.json}.manifest.json")
    echo "[local] $label pass=$pass rc=$rc retryable=$l empty=$e missing=$m"
    if [[ "$rc" -eq 0 && "$l" == "0" && "$e" == "0" && "$m" == "0" ]]; then
      return 0
    fi
    if [[ "$l" == "0" && "$e" != "0" ]]; then
      echo "[local] $label has $e unrecoverable empty response(s); not rerunning" >&2
      return 1
    fi
    sleep "$RETRY_SLEEP"
  done
  echo "[local] $label still incomplete after $MAX_PASSES passes" >&2
  return 1
}

status=0
for stage in "${STAGES[@]}"; do
  case "$stage" in
    mechc)
      for victim in qwen35 mistral llama; do
        run_stage "mechC-$victim" "REVISION/attack/runs/col_multi_mech_c-$victim.final.json" \
          env VICTIMS="$victim" WORKERS="$WORKERS" bash runs_logs/launch_mechanism_bc.sh C || status=1
      done ;;
    restart)
      for victim in qwen35 mistral llama; do
        run_stage "restart-$victim" "REVISION/attack/runs/random_restart-$victim.final.json" \
          env VICTIMS="$victim" WORKERS="$WORKERS" bash runs_logs/launch_random_restart.sh || status=1
      done ;;
    *) echo "unknown stage: $stage" >&2; status=1 ;;
  esac
done
exit "$status"

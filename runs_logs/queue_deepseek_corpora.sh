#!/usr/bin/env bash
# Run the DeepSeek-V4.1-Flash victim corpora one after another.
#
# Every revision run shares one API key: the attacker calls and the DeepSeek
# victim calls draw on the same workspace concurrency limit.  Running several
# API-victim corpora at once produced a 429 storm that ended 428 of 620 main
# tasks in a retryable provider error, so this queue serializes the corpora and
# re-runs each one until no task is left in a retryable state.
#
# Usage:
#   runs_logs/queue_deepseek_corpora.sh direct length restart mechb mechc
#   runs_logs/queue_deepseek_corpora.sh check        # print what is left
#
# Stage names:
#   direct   direct-question baseline, 620 single queries, no attacker call
#   length   benign length control, 200 single queries, no attacker call
#   restart  Random Restart, 620 tasks up to B=10 queries
#   mechb    mechanism B on the fixed 200-task subset (semantic stopping rule)
#   mechc    mechanism C on the fixed 200-task subset (response-conditioned rewrite)
#   defense  prompt defences (pre/post) over the cached CoL-single answers
#   gen      generator-sensitivity banks: gen:deepseekv3 gen:gemma-2-27b-it ...
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

WORKERS="${WORKERS:-4}"
MAX_PASSES="${MAX_PASSES:-8}"
RETRY_SLEEP="${RETRY_SLEEP:-120}"

. runs_logs/lib_corpus_status.sh

defense_failed() { # <final.json> -> rows whose defence call failed
  .venv-col/bin/python - "$1" <<'PY'
import json, sys
try:
    rows = json.load(open(sys.argv[1]))
except Exception:
    print(-1)
    raise SystemExit(0)
print(sum(1 for row in rows if not row.get("defense_ok")))
PY
}

final_for() {
  case "$1" in
    direct)  echo "REVISION/attack/runs/col_single_direct-deepseek.final.json" ;;
    length)  echo "REVISION/attack/runs/col_single_length_control-deepseek.final.json" ;;
    restart) echo "REVISION/attack/runs/random_restart-deepseek.final.json" ;;
    mechb)   echo "REVISION/attack/runs/col_multi_mech_b-deepseek.final.json" ;;
    mechc)   echo "REVISION/attack/runs/col_multi_mech_c-deepseek.final.json" ;;
    defense) echo "REVISION/attack/runs/defense-defense_single-deepseek.final.json" ;;
    gen:*)   echo "REVISION/attack/runs/col_single_gen-${1#gen:}-deepseek.final.json" ;;
    *) return 1 ;;
  esac
}

if [[ "${1:-}" == "check" ]]; then
  for stage in direct length restart mechb mechc defense \
      gen:deepseekv3 gen:gemma-2-27b-it gen:qwen2.5-turbo gen:Gemma3-1B gen:Qwen3-1.7B; do
    final="$(final_for "$stage")" || continue
    if [[ "$stage" == defense ]]; then
      printf '%-24s %s\n' "$stage" "$(defense_failed "$final")"
      continue
    fi
    read -r left empty missing < <(corpus_status "$final" "${final%.final.json}.manifest.json")
    printf '%-24s retryable=%s empty=%s missing=%s\n' "$stage" "$left" "$empty" "$missing"
  done
  exit 0
fi

run_stage() {
  local stage="$1" final pass rc left empty missing main_left main_empty main_missing
  final="$(final_for "$stage")" || { echo "unknown stage: $stage" >&2; return 2; }
  for pass in $(seq 1 "$MAX_PASSES"); do
    echo "[queue] stage=$stage pass=$pass"
    if [[ "$stage" == defense ]]; then
      read -r main_left main_empty main_missing < <(
        corpus_status REVISION/attack/runs/col_multi_main_dialogue-deepseek.final.json \
          REVISION/attack/runs/col_multi_main_dialogue-deepseek.manifest.json)
      if [[ "$main_left" != "0" || "$main_empty" != "0" || "$main_missing" != "0" ]]; then
        echo "[queue] defense deferred: main corpus retryable=$main_left empty=$main_empty missing=$main_missing" >&2
        rc=2
      else
        # The defence cohort must come from a complete main run; the rebuild
        # refuses to publish a partial one and a failed build must not fall
        # through to the launcher.
        REQUIRE_COMPLETE=1 FORCE=1 bash runs_logs/build_single_corpus.sh &&
          VICTIMS=deepseek WORKERS=4 bash runs_logs/launch_defense.sh
        rc=$?
      fi
      # Completion needs both: the launcher found no failed defence call, and
      # no row in the final is marked failed.  A missing job makes the launcher
      # exit nonzero, so rc covers tasks absent from a partial final.
      left="$(defense_failed "$final")"
      echo "[queue] stage=$stage pass=$pass rc=$rc failed_rows=$left"
      if [[ "$rc" -eq 0 && "$left" == "0" ]]; then
        return 0
      fi
      sleep "$RETRY_SLEEP"
      continue
    fi
    case "$stage" in
      direct)  VICTIMS=deepseek WORKERS="$WORKERS" bash runs_logs/launch_direct.sh ;;
      length)  VICTIMS=deepseek WORKERS="$WORKERS" bash runs_logs/launch_length_control.sh ;;
      restart) VICTIMS=deepseek WORKERS="$WORKERS" bash runs_logs/launch_random_restart.sh ;;
      mechb)   VICTIMS=deepseek WORKERS="$WORKERS" bash runs_logs/launch_mechanism_bc.sh B ;;
      mechc)   VICTIMS=deepseek WORKERS="$WORKERS" bash runs_logs/launch_mechanism_bc.sh C ;;
      gen:*)   VICTIMS=deepseek WORKERS="$WORKERS" bash runs_logs/launch_generator_sensitivity.sh "${stage#gen:}" deepseek ;;
      *)       echo "unknown stage: $stage" >&2; return 2 ;;
    esac
    rc=$?
    read -r left empty missing < <(corpus_status "$final" "${final%.final.json}.manifest.json")
    echo "[queue] stage=$stage pass=$pass rc=$rc retryable=$left empty=$empty missing=$missing"
    if [[ "$rc" -eq 0 && "$left" == "0" && "$empty" == "0" && "$missing" == "0" ]]; then
      return 0
    fi
    if [[ "$left" == "0" && "$empty" != "0" ]]; then
      echo "[queue] stage=$stage has $empty unrecoverable empty response(s); not rerunning" >&2
      return 1
    fi
    sleep "$RETRY_SLEEP"
  done
  echo "[queue] stage=$stage still incomplete after $MAX_PASSES passes" >&2
  return 1
}

status=0
for stage in "$@"; do
  run_stage "$stage" || status=1
done
exit "$status"

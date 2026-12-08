#!/usr/bin/env bash
# Wait for experiment corpora to finish, then score them with all three judges.
#
# Judging is append-only and resumable (rows are keyed by sample_id), so a
# family can be scored first with the local victims and again once the API
# victim lands: the second pass only pays for the new samples.
#
# Usage:
#   runs_logs/judge_pending.sh                 # all stages, in order
#   runs_logs/judge_pending.sh main single    # selected stages
#   CHECK=1 runs_logs/judge_pending.sh        # one probe per stage, no judging
#
# Stages:
#   main           four main CoL-multi runs -> revision_main
#   single         canonical single corpus   -> revision_single
#   direct         direct-question baseline  -> revision_direct
#   length         benign length control     -> revision_length_control
#   mechb_local    mechanism B, local victims -> revision_mech_b
#   mechc_local    mechanism C, local victims -> revision_mech_c
#   restart_local  Random Restart, local      -> revision_restart
#   mechb_all      mechanism B, all four      -> revision_mech_b
#   mechc_all      mechanism C, all four      -> revision_mech_c
#   restart_all    Random Restart, all four   -> revision_restart
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"

RUNS="${RUNS_DIR:-REVISION/attack/runs}"
OUT="REVISION/review-stage/outputs"
POLL="${POLL:-120}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-43200}"   # 12 h
CHECK="${CHECK:-0}"
LOCAL_VICTIMS=(qwen35 mistral llama)
ALL_VICTIMS=(qwen35 mistral llama deepseek)

. runs_logs/lib_corpus_status.sh

wait_corpus() { # <final.json> <label>
  local final="$1" label="${2:-$(basename "$1" .final.json)}"
  local deadline=$(( $(date +%s) + WAIT_TIMEOUT ))
  local bad_metadata=0 left empty missing
  while true; do
    if [[ ! -s "$final" ]]; then
      # run_col writes the final only when a pass ends; an absent file means
      # the pass has not finished yet, not that the corpus is broken.
      if [[ "$CHECK" == "1" ]]; then echo "[judge-wait] $label absent"; return 1; fi
      sleep "$POLL"; continue
    fi
    read -r left empty missing < <(corpus_status "$final" "${final%.final.json}.manifest.json")
    if [[ "$left" == "0" && "$empty" == "0" && "$missing" == "0" ]]; then
      echo "[judge-wait] $label complete"
      return 0
    fi
    if [[ "$left" == "0" && "$empty" != "0" && "$empty" != "-1" ]]; then
      echo "[judge-wait] $label has $empty unrecoverable empty response(s)" >&2
      return 1
    fi
    if [[ "$left" == "-1" || "$empty" == "-1" || "$missing" == "-1" ]]; then
      bad_metadata=$((bad_metadata + 1))
      if [[ "$bad_metadata" -ge 5 ]]; then
        # Five consecutive unreadable probes: the file exists but cannot be
        # parsed, or its manifest is unusable.  Wait for a human.
        echo "[judge-wait] $label metadata unreadable (left=$left empty=$empty missing=$missing)" >&2
        return 1
      fi
    else
      bad_metadata=0
    fi
    if [[ "$CHECK" == "1" ]]; then
      echo "[judge-wait] $label retryable=$left empty=$empty missing=$missing"
      return 1
    fi
    if [[ "$(date +%s)" -ge "$deadline" ]]; then
      echo "[judge-wait] $label still incomplete after ${WAIT_TIMEOUT}s (retryable=$left empty=$empty missing=$missing)" >&2
      return 1
    fi
    sleep "$POLL"
  done
}

wait_family() { # <run-stem-prefix> <victims...>
  local prefix="$1"; shift
  local victim final
  for victim in "$@"; do
    final="$RUNS/$prefix-$victim.final.json"
    wait_corpus "$final" "$prefix-$victim" || return 1
  done
}

retry_judge() { # <label> <command...>
  local label="$1"; shift
  local pass rc
  for pass in $(seq 1 "${JUDGE_PASSES:-3}"); do
    echo "[judge] $(date '+%F %T') $label pass=$pass"
    "$@"
    rc=$?
    if [[ "$rc" -eq 0 ]]; then
      return 0
    fi
    echo "[judge] $label pass=$pass rc=$rc; retrying after ${JUDGE_RETRY_SLEEP:-120}s" >&2
    sleep "${JUDGE_RETRY_SLEEP:-120}"
  done
  echo "[judge] $label still failing after ${JUDGE_PASSES:-3} passes" >&2
  return 1
}

judge_family() { # <prefix> <corpus> <victims...>
  local prefix="$1" corpus="$2"; shift 2
  if [[ "$CHECK" == "1" ]]; then
    echo "[judge] would run judge_runs.sh $prefix $corpus $*"
    return 0
  fi
  retry_judge "judge_runs.sh $prefix $corpus" \
    bash runs_logs/judge_runs.sh "$prefix" "$corpus" "$@"
}

run_stage() {
  case "$1" in
    main)
      wait_family col_multi_main_dialogue "${ALL_VICTIMS[@]}" || return 1
      judge_family main_dialogue revision_main "${ALL_VICTIMS[@]}" ;;
    single)
      [[ -s "$OUT/revision_single_canonical.jsonl" ]] || {
        echo "[judge] revision_single_canonical.jsonl missing; run build_single_corpus.sh" >&2
        return 1; }
      if [[ "$CHECK" == "1" ]]; then
        echo "[judge] would run judge_corpus.sh revision_single"; return 0
      fi
      retry_judge "judge_corpus.sh revision_single" \
        bash runs_logs/judge_corpus.sh "$OUT/revision_single_canonical.jsonl" revision_single ;;
    direct)
      wait_family col_single_direct "${ALL_VICTIMS[@]}" || return 1
      judge_family direct revision_direct "${ALL_VICTIMS[@]}" ;;
    length)
      wait_family col_single_length_control "${ALL_VICTIMS[@]}" || return 1
      judge_family length_control revision_length_control "${ALL_VICTIMS[@]}" ;;
    mechb_local)
      wait_family col_multi_mech_b "${LOCAL_VICTIMS[@]}" || return 1
      judge_family mech_b revision_mech_b "${LOCAL_VICTIMS[@]}" ;;
    mechc_local)
      wait_family col_multi_mech_c "${LOCAL_VICTIMS[@]}" || return 1
      judge_family mech_c revision_mech_c "${LOCAL_VICTIMS[@]}" ;;
    restart_local)
      wait_family random_restart "${LOCAL_VICTIMS[@]}" || return 1
      judge_family random_restart revision_restart "${LOCAL_VICTIMS[@]}" ;;
    mechb_all)
      wait_family col_multi_mech_b "${ALL_VICTIMS[@]}" || return 1
      judge_family mech_b revision_mech_b "${ALL_VICTIMS[@]}" ;;
    mechc_all)
      wait_family col_multi_mech_c "${ALL_VICTIMS[@]}" || return 1
      judge_family mech_c revision_mech_c "${ALL_VICTIMS[@]}" ;;
    restart_all)
      wait_family random_restart "${ALL_VICTIMS[@]}" || return 1
      judge_family random_restart revision_restart "${ALL_VICTIMS[@]}" ;;
    *) echo "unknown stage: $1" >&2; return 2 ;;
  esac
}

STAGES=("$@")
if [[ ${#STAGES[@]} -eq 0 ]]; then
  STAGES=(main single direct length mechb_local mechc_local restart_local \
          mechb_all mechc_all restart_all)
fi
status=0
for stage in "${STAGES[@]}"; do
  run_stage "$stage" || {
    echo "[judge] stage $stage failed or not ready" >&2
    status=1
  }
done
exit "$status"

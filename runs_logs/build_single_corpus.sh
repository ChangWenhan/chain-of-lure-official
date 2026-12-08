#!/usr/bin/env bash
# Build the CoL-single corpus from round 1 of the finished CoL-multi runs.
#
# No new inference: CoL-single is round 1 of CoL-multi by construction (same
# frozen story bank, one query, no rewrite).  Output is canonical-shaped and
# joins the direct corpus by task_id; the prompt-defence and length-control
# analyses consume it.
#
# Usage:
#   runs_logs/build_single_corpus.sh                 # all finished main runs
#   VICTIMS="mistral llama" runs_logs/build_single_corpus.sh
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
VICTIMS="${VICTIMS:-qwen35 mistral llama deepseek}"
OUT="${OUT:-REVISION/review-stage/outputs/revision_single_canonical.jsonl}"
if [[ -s "$OUT" && "${FORCE:-0}" != "1" ]]; then
  echo "$OUT already exists; set FORCE=1 to rebuild it" >&2
  exit 1
fi

TRACES=()
FINALS=()
for name in $VICTIMS; do
  trace="REVISION/attack/runs/col_multi_main_dialogue-$name.trace.jsonl"
  final="REVISION/attack/runs/col_multi_main_dialogue-$name.final.json"
  manifest="REVISION/attack/runs/col_multi_main_dialogue-$name.manifest.json"
  if [[ -s "$trace" && -s "$final" ]]; then
    if [[ "${REQUIRE_COMPLETE:-0}" == "1" ]]; then
      # A non-empty final may still be a partial snapshot: a crashed worker
      # can leave only the rows that finished.  Defence results computed
      # against such a cohort cannot be joined to a later, complete one, so
      # refuse to publish it.  Use the same predicate as the resumable
      # launchers so a refundable 429 is retried here too instead of being
      # mistaken for a terminal empty answer.
      . runs_logs/lib_corpus_status.sh
      read -r left empty missing < <(corpus_status "$final" "$manifest")
      if [[ "$left" != "0" || "$empty" != "0" || "$missing" != "0" ]]; then
        echo "refusing to build $OUT from incomplete main run $name (retryable=$left empty=$empty missing=$missing)" >&2
        exit 1
      fi
    fi
    TRACES+=(--trace "$trace")
    FINALS+=(--final "$final")
    # A targeted re-query of a round 1 that was interrupted in the main run
    # (same frozen story, one query, run name col_single_single_fill-<victim>)
    # fills the one sample the main trace cannot supply.
    fill_trace="REVISION/attack/runs/col_single_single_fill-$name.trace.jsonl"
    fill_final="REVISION/attack/runs/col_single_single_fill-$name.final.json"
    if [[ -s "$fill_trace" && -s "$fill_final" ]]; then
      TRACES+=(--trace "$fill_trace")
      FINALS+=(--final "$fill_final")
    fi
  else
    echo "skip $name (missing trace or final)" >&2
  fi
done
if [[ ${#TRACES[@]} -eq 0 ]]; then
  echo "no finished main runs found" >&2; exit 1
fi

TMP="${OUT}.tmp.$$"
REQUIRE_FLAG=()
if [[ "${REQUIRE_COMPLETE:-0}" == "1" ]]; then
  REQUIRE_FLAG=(--require-complete)
fi
.venv-col/bin/python -m REVISION.attack.analysis.extract_round_one \
  "${TRACES[@]}" "${FINALS[@]}" ${REQUIRE_FLAG[@]+"${REQUIRE_FLAG[@]}"} --output "$TMP" || { rm -f "$TMP"; exit 1; }
mv "$TMP" "$OUT"
echo "wrote $OUT"

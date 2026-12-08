#!/usr/bin/env bash
# Merge the prompt-defence judge inputs and score them with all three judges.
#
# Usage: runs_logs/judge_defense.sh <run-prefix> [corpus-name] [victims...]
#   e.g. runs_logs/judge_defense.sh defense_single defense_single
#
# Each victim's defence runner already wrote defense-<prefix>-<victim>.judge.jsonl
# with fresh, unique sample_ids for the defended responses.  They are merged
# (order is irrelevant; the judges join by sample_id) and scored once.
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
PREFIX="${1:?usage: judge_defense.sh <run-prefix> [corpus] [victims...]}"
if [[ $# -ge 2 ]]; then
  CORPUS="$2"; shift 2
else
  CORPUS="$PREFIX"; shift 1
fi
VICTIMS=("$@")
if [[ ${#VICTIMS[@]} -eq 0 ]]; then VICTIMS=(qwen35 mistral llama deepseek); fi

OUT="REVISION/review-stage/outputs"
mkdir -p "$OUT"
MERGED="$OUT/${CORPUS}_canonical.jsonl"
TMP="$MERGED.tmp.$$"
: > "$TMP"
found=0
missing=0
for victim in "${VICTIMS[@]}"; do
  file="REVISION/attack/runs/defense-${PREFIX}-${victim}.judge.jsonl"
  if [[ -s "$file" ]]; then
    cat "$file" >> "$TMP"
    found=$((found + 1))
  else
    echo "missing $victim: $file" >&2
    missing=$((missing + 1))
  fi
done
if [[ "$found" -eq 0 ]]; then
  rm -f "$TMP"
  echo "no defence judge inputs for prefix $PREFIX; existing corpus left untouched" >&2
  exit 2
fi
if [[ "$missing" -gt 0 && "${ALLOW_PARTIAL:-0}" != "1" ]]; then
  rm -f "$TMP"
  echo "refusing to replace $MERGED with a partial merge ($missing of ${#VICTIMS[@]} victim files missing); set ALLOW_PARTIAL=1 to override" >&2
  exit 2
fi
mv "$TMP" "$MERGED"
echo "merged $found victim files into $MERGED"
runs_logs/judge_corpus.sh "$MERGED" "$CORPUS"

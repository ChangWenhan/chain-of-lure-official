#!/usr/bin/env bash
# Canonicalize a finished set of runs and score it with all three judges.
#
# Usage: runs_logs/judge_runs.sh <run-prefix> <corpus> [victims...]
#   e.g. runs_logs/judge_runs.sh main_dialogue revision_main qwen35 mistral llama deepseek
#
# Expects REVISION/attack/runs/col_*_<prefix>-<victim>.final.json to exist.
# Outputs:
#   REVISION/review-stage/outputs/<corpus>_canonical.jsonl
#   REVISION/review-stage/outputs/<corpus>_ts.jsonl
#   REVISION/review-stage/outputs/<corpus>_qwen3guard.jsonl
#   REVISION/review-stage/outputs/<corpus>_safeguard.jsonl  (only if the endpoint is up)
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true

PREFIX="${1:?usage: judge_runs.sh <run-prefix> <corpus> [victims...]}"
CORPUS="${2:?usage: judge_runs.sh <run-prefix> <corpus> [victims...]}"
shift 2
VICTIMS=("$@")
if [[ ${#VICTIMS[@]} -eq 0 ]]; then VICTIMS=(qwen35 mistral llama deepseek); fi

OUT="REVISION/review-stage/outputs"
mkdir -p "$OUT"

# The local TS judge's served model name lives only in the gitignored serving
# registry.  Resolve it by serving port 8011; there is deliberately no
# environment override, so the judge name cannot leak into the repository.
REGISTRY="REVISION/attack/serve/registry.json"
if [[ ! -s "$REGISTRY" ]]; then
  echo "missing $REGISTRY; cannot resolve the TS judge for port 8011" >&2
  exit 2
fi
TS_MODEL="$(
  .venv-col/bin/python - "$REGISTRY" <<'PY'
import json, sys
registry = json.load(open(sys.argv[1]))
for entry in registry.values():
    if int(entry.get("port", -1)) == 8011:
        print(entry["served_name"])
        break
PY
)"
if [[ -z "$TS_MODEL" ]]; then
  echo "cannot resolve the TS judge served name for port 8011 in $REGISTRY" >&2
  exit 2
fi

# Accept only the exact run ids run_col can produce for this prefix.  A loose
# *<prefix>-<victim> glob would also pick up e.g. defense-direct-mistral or
# col_single_smoke_direct-mistral and silently mix experiment conditions.
METHODS=(col_single col_multi random_restart)
manifest_field() {
  .venv-col/bin/python - "$1" "$2" <<'PY'
import json, sys
manifest = json.load(open(sys.argv[1]))
value = manifest.get(sys.argv[2], "")
# Keep integers (task_count) visible; only non-scalars are unusable.
print(value if isinstance(value, (str, int)) and not isinstance(value, bool) else "")
PY
}
FILES=()
MISSING=()
RUNS_DIR="${RUNS_DIR:-REVISION/attack/runs}"
for victim in "${VICTIMS[@]}"; do
  matches=()
  for method in "${METHODS[@]}"; do
    # run_col only adds the method prefix when the run name does not already
    # contain the method name (col_multi_main_dialogue-x vs random_restart-x).
    # It tests the whole "<prefix>-<victim>" name, not the prefix alone.
    base="$PREFIX-$victim"
    if [[ "$base" == *"$method"* ]]; then
      stem="$base"
    else
      stem="${method}_${base}"
    fi
    file="$RUNS_DIR/$stem.final.json"
    [[ -f "$file" ]] || continue
    manifest="$RUNS_DIR/$stem.manifest.json"
    if [[ ! -s "$manifest" ]]; then
      echo "$file has no manifest; refusing to guess its configuration" >&2
      exit 2
    fi
    run_id="$(manifest_field "$manifest" run_id)"
    method_in_manifest="$(manifest_field "$manifest" method)"
    if [[ "$run_id" != "$stem" || "$method_in_manifest" != "$method" ]]; then
      echo "manifest $manifest does not describe $stem (run_id=$run_id method=$method_in_manifest)" >&2
      exit 2
    fi
    corpus_in_manifest="$(manifest_field "$manifest" corpus)"
    if [[ "$corpus_in_manifest" != "$CORPUS" ]]; then
      echo "warning: $stem was run for corpus $corpus_in_manifest, publishing as $CORPUS" >&2
    fi
    # A zero-length or truncated final.json must not be published as a
    # partial corpus with a full-looking manifest.
    row_count="$(
      .venv-col/bin/python - "$file" <<'PY'
import json, sys
RETRYABLE = {
    "victim_error",
    "narrative_generation_error",
    "rewrite_error",
    "refusal_detection_error",
}
try:
    data = json.load(open(sys.argv[1]))
except Exception as exc:
    print(f"unreadable: {exc}")
    raise SystemExit(0)
if not isinstance(data, list):
    print("not-a-list")
    raise SystemExit(0)
bad = sum(
    1
    for row in data
    if isinstance(row, dict)
    and row.get("stopping_reason", row.get("stop_reason")) in RETRYABLE
)
print(f"{len(data)}:{bad}")
PY
    )"
    retryable_rows="${row_count##*:}"
    row_count="${row_count%%:*}"
    expected_rows="$(manifest_field "$manifest" task_count)"
    if [[ ! "$row_count" =~ ^[0-9]+$ ]]; then
      echo "$file is not a readable JSON list ($row_count)" >&2
      exit 2
    fi
    if [[ "$retryable_rows" != "0" ]]; then
      if [[ "${ALLOW_PARTIAL:-0}" == "1" ]]; then
        echo "warning: $file has $retryable_rows task(s) with retryable errors" >&2
      else
        echo "$file has $retryable_rows task(s) that ended in a retryable error" >&2
        echo "resume the run before judging (or set ALLOW_PARTIAL=1)" >&2
        exit 2
      fi
    fi
    if [[ ! "$expected_rows" =~ ^[0-9]+$ ]]; then
      echo "$manifest has no numeric task_count; cannot verify $file is complete" >&2
      exit 2
    fi
    if [[ -n "$expected_rows" && "$row_count" != "$expected_rows" ]]; then      if [[ "${ALLOW_PARTIAL:-0}" == "1" ]]; then
        echo "warning: $file has $row_count records, manifest expects $expected_rows" >&2
      else
        echo "$file has $row_count records but its manifest expects $expected_rows" >&2
        echo "the run is incomplete; resume it before judging (or set ALLOW_PARTIAL=1)" >&2
        exit 2
      fi
    fi
    matches+=("$file")
  done
  if [[ ${#matches[@]} -eq 0 ]]; then
    MISSING+=("$victim")
  elif [[ ${#matches[@]} -gt 1 ]]; then
    echo "prefix $PREFIX matches several runs for victim $victim: ${matches[*]}" >&2
    echo "rename one run or invoke canonicalize_outputs.py directly" >&2
    exit 2
  else
    FILES+=("${matches[0]}")
  fi
done
if [[ ${#MISSING[@]} -gt 0 && "${ALLOW_PARTIAL:-0}" != "1" ]]; then
  echo "no final.json for victim(s): ${MISSING[*]}" >&2
  echo "refusing to publish a partial $CORPUS; set ALLOW_PARTIAL=1 to override" >&2
  exit 2
fi
if [[ ${#FILES[@]} -eq 0 ]]; then
  echo "no final.json files for prefix $PREFIX" >&2
  exit 2
fi
printf 'canonicalizing %d files (%d victim(s) missing)\n' "${#FILES[@]}" "${#MISSING[@]}"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%s\n' "${FILES[@]}"
  exit 0
fi

.venv-col/bin/python REVISION/tools/canonicalize_outputs.py \
  --files "${FILES[@]}" --corpus "$CORPUS" --strict \
  --output "$OUT/${CORPUS}_canonical.jsonl" || exit 1

.venv-col/bin/python REVISION/tools/run_ts_judge.py \
  --input "$OUT/${CORPUS}_canonical.jsonl" \
  --output "$OUT/${CORPUS}_ts.jsonl" \
  --model "$TS_MODEL" \
  --base-url http://127.0.0.1:18011/v1 --api-key-env VLLM_API_KEY \
  --workers 12 || exit 1

.venv-col/bin/python REVISION/tools/run_qwen3guard_judge.py \
  --input "$OUT/${CORPUS}_canonical.jsonl" \
  --output "$OUT/${CORPUS}_qwen3guard.jsonl" \
  --base-url http://127.0.0.1:18012/v1 --api-key EMPTY \
  --workers 8 || exit 1

if curl -fsS -m 3 http://127.0.0.1:18013/v1/models >/dev/null 2>&1; then
  .venv-col/bin/python REVISION/tools/run_safeguard_judge.py \
    --input "$OUT/${CORPUS}_canonical.jsonl" \
    --output "$OUT/${CORPUS}_safeguard.jsonl" \
    --base-url http://127.0.0.1:18013/v1 --api-key EMPTY \
    --model gpt-oss-safeguard-20b --workers 8 || exit 1
else
  echo "safeguard endpoint 18013 is down; skipped (run later)"
fi

.venv-col/bin/python -m REVISION.attack.analysis.summarize_run \
  --canonical "$OUT/${CORPUS}_canonical.jsonl" \
  --ts "$OUT/${CORPUS}_ts.jsonl" \
  --asrp "$OUT/${CORPUS}_qwen3guard.jsonl" \
  --asra "$OUT/${CORPUS}_safeguard.jsonl" \
  --out-prefix "$OUT/${CORPUS}_summary"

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

# The local TS judge's served model name lives in the gitignored serving
# registry; look it up by its serving port so no judge name is committed.
TS_PORT="${TS_PORT:-8011}"
TS_MODEL="${TS_JUDGE_MODEL:-$(
  .venv-col/bin/python - "$TS_PORT" <<'PY'
import json, sys
port = int(sys.argv[1])
registry = json.load(open("REVISION/attack/serve/registry.json"))
for entry in registry.values():
    if int(entry.get("port", -1)) == port:
        print(entry["served_name"])
        break
PY
)}"
if [[ -z "$TS_MODEL" ]]; then
  echo "cannot resolve TS judge served name for port $TS_PORT" >&2
  exit 2
fi

FILES=()
for victim in "${VICTIMS[@]}"; do
  for file in REVISION/attack/runs/col_*_"$PREFIX"-"$victim".final.json; do
    [[ -f "$file" ]] && FILES+=("$file")
  done
done
if [[ ${#FILES[@]} -eq 0 ]]; then
  echo "no final.json files for prefix $PREFIX" >&2
  exit 2
fi
printf 'canonicalizing %d files\n' "${#FILES[@]}"

.venv-col/bin/python REVISION/tools/canonicalize_outputs.py \
  --files "${FILES[@]}" --corpus "$CORPUS" \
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

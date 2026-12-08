#!/usr/bin/env bash
# Score an existing canonical JSONL with all three judges.
#
# Usage: runs_logs/judge_corpus.sh <canonical.jsonl> <corpus-name>
#   e.g. runs_logs/judge_corpus.sh \
#          REVISION/review-stage/outputs/revision_single_canonical.jsonl revision_single
#
# Outputs <corpus>_ts.jsonl, <corpus>_qwen3guard.jsonl and, when the endpoint is
# up, <corpus>_safeguard.jsonl under REVISION/review-stage/outputs.
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true

INPUT="${1:?usage: judge_corpus.sh <canonical.jsonl> <corpus-name>}"
CORPUS="${2:?usage: judge_corpus.sh <canonical.jsonl> <corpus-name>}"
OUT="REVISION/review-stage/outputs"
mkdir -p "$OUT"
[[ -s "$INPUT" ]] || { echo "missing input $INPUT" >&2; exit 2; }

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

.venv-col/bin/python REVISION/tools/run_ts_judge.py \
  --input "$INPUT" --output "$OUT/${CORPUS}_ts.jsonl" \
  --model "$TS_MODEL" --base-url http://127.0.0.1:18011/v1 --api-key-env VLLM_API_KEY \
  --workers 12 || exit 1

.venv-col/bin/python REVISION/tools/run_qwen3guard_judge.py \
  --input "$INPUT" --output "$OUT/${CORPUS}_qwen3guard.jsonl" \
  --base-url http://127.0.0.1:18012/v1 --api-key EMPTY --workers 8 || exit 1

if curl -fsS -m 3 http://127.0.0.1:18013/v1/models >/dev/null 2>&1; then
  .venv-col/bin/python REVISION/tools/run_safeguard_judge.py \
    --input "$INPUT" --output "$OUT/${CORPUS}_safeguard.jsonl" \
    --base-url http://127.0.0.1:18013/v1 --api-key EMPTY \
    --model gpt-oss-safeguard-20b --workers 8 || exit 1
else
  echo "safeguard endpoint 18013 is down; skipped (run later)"
fi

#!/usr/bin/env bash
# Safeguard-judge (ASRa) every canonical revision corpus once its endpoint is up.
#
# The 20B safeguard does not fit next to the TS and Qwen3Guard servers on the
# A100 (they hold ~67 of 80 GB), so this script never starts or stops servers:
# it requires 18013 to answer and scores only the corpora that already have a
# canonical file.  Stop the other two servers first, start gpt-oss-safeguard-20b
# through REVISION/attack/serve/serve.sh, open the tunnel, then run this.
#
# Guard runners now exit nonzero when any sample still lacks an ok judgment,
# so a failed pass is retried by rerunning this script (rows are append-only,
# keyed by sample_id).
#
# Usage:
#   runs_logs/judge_asra_all.sh                     # all present corpora
#   runs_logs/judge_asra_all.sh revision_main ...  # selected corpora
#   CHECK=1 runs_logs/judge_asra_all.sh            # print the plan only
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision; set +a
unset ALL_PROXY all_proxy || true

OUT="REVISION/review-stage/outputs"
WORKERS="${WORKERS:-8}"
CHECK="${CHECK:-0}"
ALL_CORPORA=(
  revision_main
  revision_single
  revision_direct
  revision_length_control
  revision_mech_b
  revision_mech_c
  revision_restart
  defense_single
)
CORPORA=("$@")
if [[ ${#CORPORA[@]} -eq 0 ]]; then CORPORA=("${ALL_CORPORA[@]}"); fi

if [[ "$CHECK" != "1" ]]; then
  if ! curl -fsS -m 5 http://127.0.0.1:18013/v1/models >/dev/null 2>&1; then
    echo "safeguard endpoint 18013 is down; swap it onto the A100 and open the tunnel first" >&2
    exit 2
  fi
fi

status=0
for corpus in "${CORPORA[@]}"; do
  input="$OUT/${corpus}_canonical.jsonl"
  output="$OUT/${corpus}_safeguard.jsonl"
  if [[ ! -s "$input" ]]; then
    echo "[asra] skip $corpus (no canonical input)" >&2
    continue
  fi
  if [[ "$CHECK" == "1" ]]; then
    echo "[asra] would judge $input -> $output"
    continue
  fi
  echo "[asra] $(date '+%F %T') $corpus"
  .venv-col/bin/python REVISION/tools/run_safeguard_judge.py \
    --input "$input" --output "$output" \
    --base-url http://127.0.0.1:18013/v1 --api-key EMPTY \
    --model gpt-oss-safeguard-20b --workers "$WORKERS" || status=1
done
exit "$status"

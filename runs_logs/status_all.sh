#!/usr/bin/env bash
# Compact status dashboard for the revision experiments and judges.
#
# Usage: runs_logs/status_all.sh
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
date '+== %F %T =='
. runs_logs/lib_corpus_status.sh
RUNS=REVISION/attack/runs
OUT=REVISION/review-stage/outputs

echo "-- runs --"
ps -eo pid,etime,args | grep -E "python -m REVISION.attack|run_defense" | grep -v grep \
  | sed -E 's/.*--run-name ([^ ]+).*/  \1/' | sort | uniq -c

echo "-- corpora (retryable empty missing) --"
for pattern in col_multi_main_dialogue col_single_direct col_single_length_control \
               col_multi_mech_b col_multi_mech_c random_restart defense-defense_single; do
  for f in "$RUNS/$pattern"-*.final.json; do
    [[ -e "$f" ]] || continue
    printf '  %-42s ' "$(basename "$f" .final.json)"
    if [[ "$pattern" == defense-defense_single ]]; then
      .venv-col/bin/python - "$f" <<'PY'
import json, sys
try:
    rows = json.load(open(sys.argv[1]))
except Exception:
    print("unreadable"); raise SystemExit(0)
print(f"failed_defence={sum(1 for r in rows if not r.get('defense_ok'))}/{len(rows)}")
PY
    else
      corpus_status "$f" "${f%.final.json}.manifest.json"
    fi
  done
done

echo "-- canonical / judges (latest ok) --"
for corpus in revision_main revision_single revision_direct revision_length_control \
              revision_mech_b revision_mech_c revision_restart defense_single; do
  printf '  %-26s ' "$corpus"
  .venv-col/bin/python - "$OUT" "$corpus" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1]); name = sys.argv[2]
canon = out / f"{name}_canonical.jsonl"

def latest_ok(path):
    latest = {}
    errors = 0
    if not path.exists():
        return None, 0
    with path.open(encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                errors += 1
                continue
            sid = row.get("sample_id")
            if sid:
                latest[str(sid)] = row.get("parse_status")
    return latest, errors

current = set()
if canon.exists():
    with canon.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if row.get("sample_id"):
                    current.add(str(row["sample_id"]))
n = len(current)
parts = [f"canon={n}"]
for judge, suffix in (("ts", "ts"), ("asrp", "qwen3guard"), ("asra", "safeguard")):
    latest, errors = latest_ok(out / f"{name}_{suffix}.jsonl")
    if latest is None:
        parts.append(f"{judge}=missing")
    else:
        ok = sum(1 for sid in current if latest.get(sid) == "ok")
        parts.append(f"{judge}={ok}" + (f"({errors}e)" if errors else ""))
print(" ".join(parts))
PY
done

echo "-- endpoints --"
for p in 8002 18002 18003 18011 18012 18013; do
  if curl -fsS -m 2 "http://127.0.0.1:$p/v1/models" >/dev/null 2>&1; then echo "  up   $p"; else echo "  down $p"; fi
done

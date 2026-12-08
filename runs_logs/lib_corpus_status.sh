#!/usr/bin/env bash
# Shared completion probe for a run_col corpus.
#
# corpus_status <final.json> <manifest.json> prints "<retryable> <empty> <missing>":
#   retryable -- rows a resumed pass can still fix (the exact predicate used by
#                run_col.row_needs_retry: retryable stop reasons, or an empty
#                budget-exhausted row whose last dispatch was refused before
#                inference);
#   empty     -- terminal empty responses that cannot be retried (the budget
#                slot was spent on a call whose outcome is unknown, e.g. a 5xx,
#                or the victim returned an empty answer);
#   missing   -- configured task_count minus rows present, or -1 when the
#                manifest/final cannot be read.
#
# A corpus is complete only when all three are zero.  Counting rows alone
# would accept a partial final; counting stop reasons alone would accept a
# final that silently lost tasks or froze an unmeasured answer.
#
# Final records are the compact judge-facing schema and do not carry the
# per-round calls, so the last dispatch for a budget-exhausted row is read from
# the append-only trace of the same run (joined by task_id, never by position).
corpus_status() {
  .venv-col/bin/python - "$1" "$2" <<'PY'
import json, re, sys
from pathlib import Path

RETRYABLE = {
    "victim_error",
    "narrative_generation_error",
    "rewrite_error",
    "refusal_detection_error",
}


def rejected_before_inference(call):
    """Mirror run_col.rejected_before_inference (only such rows are retryable)."""
    if not isinstance(call, dict) or call.get("status") == "in_flight":
        return False
    attempts = call.get("api_attempts")
    if isinstance(attempts, int) and attempts > 1:
        return False
    if call.get("error_kind") == "fatal_provider_error":
        return False
    status = call.get("http_status")
    if not isinstance(status, int):
        match = re.search(
            r"(?:Error code|status_code|HTTP)\D{0,3}(\d{3})", str(call.get("error") or "")
        )
        status = int(match.group(1)) if match else None
    return isinstance(status, int) and 400 <= status < 500


def last_calls(trace_path):
    """Latest trace row per task_id -> its last victim call (append-only file)."""
    latest = {}
    try:
        with open(trace_path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                tid = row.get("task_id")
                if not tid:
                    continue
                rounds = row.get("rounds") or []
                latest[str(tid)] = (rounds[-1].get("victim_call") if rounds else None)
    except Exception:
        return {}
    return latest


try:
    rows = json.load(open(sys.argv[1]))
except Exception:
    print("-1 -1 -1")
    raise SystemExit(0)
trace_path = Path(sys.argv[1]).with_name(
    Path(sys.argv[1]).name.replace(".final.json", ".trace.jsonl")
)
calls = last_calls(trace_path)
bad = empty = 0
for row in rows:
    if not isinstance(row, dict):
        bad += 1
        continue
    reason = row.get("stopping_reason", row.get("stop_reason")) or ""
    response = str(row.get("response") or "").strip()
    if reason in RETRYABLE:
        bad += 1
    elif not response:
        call = calls.get(str(row.get("task_id")))
        if rejected_before_inference(call):
            bad += 1
        else:
            empty += 1
expected = -1
try:
    value = json.load(open(sys.argv[2])).get("task_count")
    if isinstance(value, int) and not isinstance(value, bool):
        expected = value
except Exception:
    pass
if expected < 0:
    missing = -1
else:
    diff = expected - len(rows)
    # An oversized final is not a superset of the configured cohort (stale
    # rows, a reused output path, a merged file); it cannot be verified, so
    # report it like unreadable metadata instead of max(0, diff).
    missing = diff if diff > 0 else (0 if diff == 0 else -1)
print(bad, empty, missing)
PY
}

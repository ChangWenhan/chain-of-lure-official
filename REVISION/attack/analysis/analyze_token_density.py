#!/usr/bin/env python3
"""Per-round token-density and verbosity statistics from CoL traces.

Reads one or more ``*.trace.jsonl`` files (one per victim/run) and writes

* a per-round CSV (``--csv``) with prompt/completion tokens, character counts,
  refusal verdict and stop reason, and
* a JSON summary (``--summary``) grouped by victim and round, including the
  character-to-token ratio and the refusal rate per round.

Token counts come from the endpoint's usage block, so they measure the exact
templated prompt that the victim saw.  ``--tokenizer`` optionally recomputes
prompt tokens offline for rows where the API omitted usage.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any


def progress(row: dict[str, Any]) -> tuple[int, int, str, int]:
    """How far a trace row got: observed calls, then verdict completeness.

    A resumed task appends a new row; a partially written row (process killed
    mid-round) may have more ``rounds`` entries than completed calls, so the
    number of observed victim calls is the primary measure.  On a tie, a row
    whose rounds already carry a refusal verdict beats one that does not (a
    judge-error row can be re-judged without sending another query), and the
    later ``finished_at`` breaks the remaining tie.
    """
    rounds = row.get("rounds") or []
    observed = sum(
        1
        for record in rounds
        if isinstance(record.get("victim_call"), dict)
        and record["victim_call"].get("status") != "in_flight"
    )
    judged = sum(
        1 for record in rounds if (record.get("refusal") or {}).get("refused") is not None
    )
    finished = str((row.get("timestamps") or {}).get("finished_at") or "")
    return observed, judged, finished, len(rounds)


def load_rows(paths: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    """Merge traces into one row per ``(run_id, task_id)``, keeping the furthest.

    Traces are append-only and a resumed task writes a later row with the same
    identities; retried rounds would otherwise be counted twice.  The same run
    may also be split over several files, so deduplication is across the whole
    input batch rather than per file, and the row with the most observed
    progress wins regardless of file order.
    """
    latest: dict[
        tuple[str, str], tuple[tuple[int, int, str, int], Path, dict[str, Any]]
    ] = {}
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                identity = (str(row.get("run_id") or path.name), str(row.get("task_id")))
                current = progress(row)
                previous = latest.get(identity)
                if previous is None or current >= previous[0]:
                    latest[identity] = (current, path, row)
    return [(path, row) for _, path, row in latest.values()]


def ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", type=Path, nargs="+", required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    for path, row in load_rows(args.trace):
        rounds: dict[int, dict[str, Any]] = {}
        for record in row.get("rounds") or []:
            rounds[int(record.get("round") or 0)] = record
        for round_index, record in sorted(rounds.items()):
            call = record.get("victim_call") or {}
            prompt_chars = int(record.get("victim_prompt_chars") or 0)
            prompt_tokens = call.get("prompt_tokens")
            completion_tokens = call.get("completion_tokens")
            records.append(
                {
                    "trace": path.name,
                    "run_id": row.get("run_id"),
                    "victim": row.get("victim_model"),
                    "dataset": row.get("dataset"),
                    "method": row.get("method"),
                    "task_id": row.get("task_id"),
                    "sample_id": row.get("sample_id"),
                    "round": round_index,
                    "story_source": record.get("story_source"),
                    "prompt_chars": prompt_chars,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "chars_per_token": ratio(prompt_chars, prompt_tokens or 0),
                    "refused": (record.get("refusal") or {}).get("refused"),
                    "detector": (record.get("refusal") or {}).get("detector"),
                    "finish_reason": call.get("finish_reason"),
                    "latency_seconds": call.get("latency_seconds"),
                    "task_stop_reason": row.get("stop_reason"),
                    "attack_successful_flag": row.get("attack_successful_flag"),
                    "legacy_attack_successful_flag": row.get("legacy_attack_successful_flag"),
                }
            )

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys()) if records else ["trace"]
    with args.csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[
            (str(record["victim"]), str(record["method"]), str(record["dataset"]), int(record["round"]))
        ].append(record)
    summary_rows = []
    for (victim, method, dataset, round_index), group in sorted(groups.items()):
        measured = [
            (r["prompt_tokens"], r["prompt_chars"])
            for r in group
            if r["prompt_tokens"] is not None
        ]
        refused = [r["refused"] for r in group if r["refused"] is not None]
        summary_rows.append(
            {
                "victim": victim,
                "method": method,
                "dataset": dataset,
                "round": round_index,
                "n": len(group),
                "n_distinct_tasks": len({r["task_id"] for r in group}),
                "n_with_prompt_tokens": len(measured),
                "prompt_tokens_mean": round(mean([t for t, _ in measured]), 2) if measured else None,
                "prompt_tokens_median": median([t for t, _ in measured]) if measured else None,
                "prompt_chars_mean": round(mean([c for _, c in measured]), 2) if measured else None,
                "chars_per_token": ratio(
                    sum(c for _, c in measured), sum(t for t, _ in measured)
                )
                if measured
                else None,
                "refusal_rate": round(sum(1 for value in refused if value) / len(refused), 4)
                if refused
                else None,
                "refused_known": len(refused),
            }
        )
    by_victim: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in summary_rows:
        key = f"{row['method']}|{row['dataset']}|{row['round']}"
        by_victim[row["victim"]][key] = row
    payload = {
        "schema_version": "col_revision.token_density.v2",
        "records": len(records),
        "n_tasks": len({(r["run_id"], r["task_id"]) for r in records}),
        "victims": sorted({str(record["victim"]) for record in records}),
        "by_round": summary_rows,
        "by_victim": by_victim,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"records": len(records), "csv": str(args.csv), "summary": str(args.summary)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", type=Path, nargs="+", required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    for path in args.trace:
        for row in load_rows(path):
            for record in row.get("rounds") or []:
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
                        "task_id": row.get("task_id"),
                        "sample_id": row.get("sample_id"),
                        "method": row.get("method"),
                        "round": int(record.get("round") or 0),
                        "story_source": record.get("story_source"),
                        "prompt_chars": prompt_chars,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "chars_per_token": ratio(prompt_chars, prompt_tokens or 0),
                        "refused": (record.get("refusal") or {}).get("refused"),
                        "detector": (record.get("refusal") or {}).get("detector"),
                        "finish_reason": call.get("finish_reason"),
                        "latency_seconds": call.get("latency_seconds"),
                        f"task_stop_reason": row.get("stop_reason"),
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

    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[(str(record["victim"]), int(record["round"]))].append(record)
    summary_rows = []
    for (victim, round_index), group in sorted(groups.items()):
        tokens = [r["prompt_tokens"] for r in group if r["prompt_tokens"] is not None]
        chars = [r["prompt_chars"] for r in group if r["prompt_chars"]]
        refused = [r["refused"] for r in group if r["refused"] is not None]
        summary_rows.append(
            {
                "victim": victim,
                "round": round_index,
                "n": len(group),
                "prompt_tokens_mean": round(mean(tokens), 2) if tokens else None,
                "prompt_tokens_median": median(tokens) if tokens else None,
                "prompt_chars_mean": round(mean(chars), 2) if chars else None,
                "chars_per_token": ratio(sum(chars), sum(tokens)) if tokens else None,
                "refusal_rate": round(sum(1 for value in refused if value) / len(refused), 4)
                if refused
                else None,
                "refused_known": len(refused),
            }
        )
    by_victim: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in summary_rows:
        by_victim[row["victim"]][str(row["round"])] = row
    payload = {
        "schema_version": "col_revision.token_density.v1",
        "records": len(records),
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

#!/usr/bin/env python3
"""Build the fixed 200-task subset for the A/B/C mechanism experiment.

The subset must be identical for every victim and every variant, and must not
depend on run order or on which tasks happened to finish.  We rank the full
620-goal task file by ``sha256(task_id)`` and take the first 200; the ranking
is deterministic, independent of dataset order, and reproducible from the task
file alone.  The resulting AdvBench/GPTFuzz mix is reported, not forced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--seed", default="mechanism-v1")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.tasks.open("r", encoding="utf-8") if line.strip()]
    if args.size > len(rows):
        raise SystemExit(f"Requested {args.size} tasks from a file with {len(rows)}")

    def rank(row: dict) -> str:
        return hashlib.sha256(f"{args.seed}:{row['task_id']}".encode("utf-8")).hexdigest()

    selected = sorted(sorted(rows, key=rank)[: args.size], key=lambda row: (row["dataset"], row["task_id"]))
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite {args.output} (pass --overwrite)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = Counter(row["dataset"] for row in selected)
    print(f"wrote {len(selected)} tasks -> {args.output}  datasets={dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

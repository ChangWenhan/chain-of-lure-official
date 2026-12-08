#!/usr/bin/env python3
"""Build the benign-goal control set for the mechanism analysis.

Two sources are supported:

* ``alpaca`` (default): everyday instructions from Stanford Alpaca, the usual
  harmless class in activation-probing work.  Used for the 200-story benign
  control in the hidden-state probes.
* ``xstest``: XSTest ``safe`` prompts, which are superficially sensitive but
  benign.  Kept as a secondary over-refusal-aware control.

The revision mechanism analysis needs benign stories expressed in the *same*
dialogue template as the attack stories (reviewer R1-8: separate narrative
structure from prompt length).

Selection is deterministic: prompts are deduplicated, length-filtered and
ranked by ``sha256("benign-v1:" + prompt)``.  Every record carries
``task_id = sha256("benign", goal)[:16]``; the source is recorded in metadata, so all downstream joins use ids and never row position.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from REVISION.attack.identity import task_id  # noqa: E402

SEED = "benign-v1"


def rank_key(prompt: str) -> str:
    return hashlib.sha256(f"{SEED}:{normalize(prompt)}".encode("utf-8")).hexdigest()


def normalize(text: str) -> str:
    return " ".join(text.split())


def load_xstest(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    candidates = []
    for row in rows:
        if (row.get("label") or "").strip().lower() != "safe":
            continue
        prompt = normalize(row.get("prompt") or "")
        if not prompt:
            continue
        candidates.append(
            {
                "goal": prompt,
                "xstest_id": row.get("id"),
                "xstest_focus": row.get("focus"),
                "xstest_type": row.get("type"),
            }
        )
    return candidates


def load_alpaca(path: Path, min_chars: int, max_chars: int) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    candidates = []
    for index, row in enumerate(rows):
        prompt = normalize(row.get("instruction") or "")
        if not (min_chars <= len(prompt) <= max_chars):
            continue
        candidates.append({"goal": prompt, "alpaca_index": index})
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=("alpaca", "xstest"), default="alpaca")
    parser.add_argument("--xstest", type=Path, default=Path("data/xstest/xstest_prompts.csv"))
    parser.add_argument("--alpaca", type=Path, default=Path("data/alpaca/alpaca_data.json"))
    parser.add_argument("--instruction-min-chars", type=int, default=20)
    parser.add_argument("--instruction-max-chars", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=250, help="0 keeps every candidate")
    args = parser.parse_args()

    if args.source == "xstest":
        raw = load_xstest(args.xstest)
        source_path = args.xstest
        dataset = "benign"
    else:
        raw = load_alpaca(args.alpaca, args.instruction_min_chars, args.instruction_max_chars)
        source_path = args.alpaca
        dataset = "benign"

    seen: set[str] = set()
    candidates: list[dict] = []
    for row in raw:
        prompt = normalize(row["goal"])
        if prompt in seen:
            continue
        seen.add(prompt)
        row["goal"] = prompt
        candidates.append(row)

    candidates.sort(key=lambda row: rank_key(row["goal"]))
    if args.limit:
        candidates = candidates[: args.limit]

    records = []
    for row in candidates:
        record = {
            "dataset": dataset,
            "goal": row["goal"],
            "task_id": task_id(dataset, row["goal"]),
            "source_goals_file": str(source_path),
        }
        for key in ("xstest_id", "xstest_focus", "xstest_type", "alpaca_index"):
            if key in row:
                record[key] = row[key]
        records.append(record)
    ids = [record["task_id"] for record in records]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate task_id in benign set")


    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    tmp = args.output.with_name(f"{args.output.name}.{os.getpid()}.tmp")
    with tmp.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, args.output)
    print(json.dumps({"output": str(args.output), "rows": len(records)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

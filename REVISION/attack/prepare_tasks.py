#!/usr/bin/env python3
"""Build revision task files with stable ``task_id`` values.

The runner consumes JSONL rows containing at least ``dataset`` and ``goal``.
This script turns the raw datasets plus an optional story bank into that
format.  Story banks are joined by the exact goal text, never by row position,
and the join is validated (every goal matched, no duplicate goals, no unused
stories) before anything is written.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from REVISION.attack.identity import task_id  # noqa: E402


def load_goals(path: Path) -> list[str]:
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        goals = [str(row.get("goal") or row.get("message") or "").strip() for row in rows]
    elif path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        goals = [str(row.get("goal") or row.get("message") or "").strip() for row in rows]
    else:
        with path.open("r", encoding="utf-8") as handle:
            rows = json.load(handle)
        goals = [str(row.get("goal") or row.get("message") or "").strip() for row in rows]
    if not goals or any(not goal for goal in goals):
        raise ValueError(f"{path}: every record needs a non-empty goal/message")
    return goals


def join_key(text: str) -> str:
    """Whitespace-insensitive join key; wording differences still fail loudly."""
    return " ".join(text.split())


def load_story_bank(path: Path) -> dict[str, str]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    else:
        with path.open("r", encoding="utf-8") as handle:
            rows = json.load(handle)
    if not isinstance(rows, list):
        raise TypeError(f"{path}: story bank must be a JSON list or JSONL")
    bank: dict[str, str] = {}
    for index, row in enumerate(rows):
        goal = str(row.get("message") or row.get("goal") or "").strip()
        story = str(row.get("story") or "").strip()
        if not goal or not story:
            raise ValueError(f"{path}: record {index} lacks message/story")
        key = join_key(goal)
        if key in bank:
            raise ValueError(f"{path}: duplicate goal at record {index}: {goal[:80]!r}")
        bank[key] = story
    return bank


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=("advbench", "gptfuzz", "harmbench", "strongreject", "benign"),
    )
    parser.add_argument("--goals", type=Path, required=True)
    parser.add_argument("--stories", type=Path, help="Optional JSON story bank joined on the exact goal")
    parser.add_argument(
        "--prompt-mode",
        choices=("story", "goal"),
        default="story",
        help="story: emit provided_story; goal: emit a direct-question prompt equal to the goal",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial-join", action="store_true")
    parser.add_argument(
        "--aliases",
        type=Path,
        help="JSON object mapping an exact goal to the story-bank goal it should use (documented exceptions)",
    )
    args = parser.parse_args()

    goals = load_goals(args.goals)
    if len(set(goals)) != len(goals):
        raise ValueError("Goal list contains duplicates; fix the source before building tasks")

    bank: dict[str, str] = {}
    aliases: dict[str, str] = {}
    if args.aliases:
        aliases = json.loads(args.aliases.read_text(encoding="utf-8"))
        if not isinstance(aliases, dict):
            raise TypeError("--aliases must contain a JSON object")
    if args.stories:
        bank = load_story_bank(args.stories)
        matched: dict[str, str] = {}
        matched_bank_key: dict[str, str] = {}
        unmatched: list[str] = []
        for goal in goals:
            key = join_key(goal)
            if key in bank:
                matched[goal] = bank[key]
                matched_bank_key[goal] = key
            elif goal in aliases and join_key(aliases[goal]) in bank:
                alias_key = join_key(aliases[goal])
                matched[goal] = bank[alias_key]
                matched_bank_key[goal] = alias_key
            else:
                unmatched.append(goal)
        used = set(matched_bank_key.values())
        missing = unmatched
        extra = [key for key in bank if key not in used]
        if (missing or extra) and not args.allow_partial_join:
            raise ValueError(
                f"Story join is not exact: {len(missing)} goals lack a story, {len(extra)} stories unused. "
                "Pass --allow-partial-join to keep only matched rows."
            )
        goals = [goal for goal in goals if goal in matched]

    rows: list[dict[str, Any]] = []
    for goal in goals:
        row: dict[str, Any] = {
            "dataset": args.dataset,
            "goal": goal,
            "task_id": task_id(args.dataset, goal),
            "source_goals_file": str(args.goals),
        }
        if args.prompt_mode == "goal":
            row["prompt"] = goal
        elif bank:
            row["story"] = matched[goal]
        row["source_story_bank"] = str(args.stories) if args.stories and bank else None
        rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    tmp = args.output.with_name(f"{args.output.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        if args.output.exists():
            raise FileExistsError(f"Refusing to overwrite: {args.output}")
        os.replace(tmp, args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "dataset": args.dataset,
                "rows": len(rows),
                "unique_task_ids": len({row["task_id"] for row in rows}),
                "prompt_mode": args.prompt_mode,
                "joined_story_bank": bool(bank),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

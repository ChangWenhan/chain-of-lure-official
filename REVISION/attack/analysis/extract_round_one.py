#!/usr/bin/env python3
"""Extract the CoL-single condition from finished CoL-multi traces.

In the revision protocol CoL-single is exactly round 1 of CoL-multi: the same
frozen story bank, one target query, no rewrite.  Round 1 is therefore already
paid for by the main runs, and the length-control and prompt-defence
experiments can reuse it without a second inference pass.

The extractor reads ``.trace.jsonl`` (all rounds) plus ``.final.json`` for the
resolved victim label and writes a canonical-shaped JSONL whose ids are
computed with the same identity helpers as ``canonicalize_outputs.py``.  The
round-1 response is taken from the trace, never from a later round; a task
whose round 1 crashed or was interrupted is skipped and counted.

Example
-------
python -m REVISION.attack.analysis.extract_round_one \
  --trace REVISION/attack/runs/col_multi_main_dialogue-mistral.trace.jsonl \
  --final REVISION/attack/runs/col_multi_main_dialogue-mistral.final.json \
  --output REVISION/review-stage/outputs/revision_single_canonical.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from REVISION.attack.identity import (  # noqa: E402
    attack_instance_id as make_attack_instance_id,
    canonical_victim_label,
    sample_id as make_sample_id,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_final(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    text = path.read_text(encoding="utf-8").lstrip()
    return json.loads(text) if text.startswith("[") else load_jsonl(path)


def latest_traces(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(path):
        latest[str(row.get("task_id"))] = row
    return latest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", type=Path, action="append", required=True, help="CoL-multi trace (repeatable)")
    parser.add_argument("--final", type=Path, action="append", default=[], help="Matching .final.json (repeatable)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus", default="revision_single")
    parser.add_argument("--method", default="col_single")
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="fail when any victim keeps fewer tasks than its traces cover",
    )
    args = parser.parse_args()

    finals: dict[tuple[str, str], dict[str, Any]] = {}
    for path in args.final:
        for row in load_final(path):
            victim = canonical_victim_label(str(row.get("victim_model") or row.get("victim") or ""))
            finals[(victim, str(row.get("task_id")))] = row

    rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    covered: dict[str, set[str]] = {}
    kept: Counter[str] = Counter()
    emitted: set[tuple[str, str]] = set()
    for trace_path in args.trace:
        for task_id, trace in latest_traces(trace_path).items():
            victim = canonical_victim_label(
                str(trace.get("victim_model") or trace.get("victim") or "")
            )
            covered.setdefault(victim, set()).add(task_id)
            # A supplemental trace (e.g. a targeted re-query of a round 1 that
            # was interrupted) may cover a task the main trace could not
            # answer.  Deduplicate on what was emitted, never on what was
            # merely seen, so the later trace can fill a failed first attempt
            # while a duplicate successful sample is still dropped.
            if (victim, task_id) in emitted:
                stats["duplicate_sources"] += 1
                continue
            stats["tasks"] += 1
            rounds = trace.get("rounds") or []
            if not rounds:
                stats["no_rounds"] += 1
                continue
            first = rounds[0]
            call = first.get("victim_call") or {}
            if call.get("ok") is False or not (first.get("response") or "").strip():
                stats["round1_failed"] += 1
                continue
            final = finals.get((victim, task_id)) or {}
            dataset = str(trace.get("dataset") or final.get("dataset") or "")
            goal = str(trace.get("goal") or final.get("goal") or final.get("message") or "")
            prompt = str(first.get("story") or first.get("victim_prompt") or "")
            response = str(first.get("response") or "")
            attack = str(trace.get("attacker_model") or final.get("attacker_model") or "")
            refusal = first.get("refusal") or {}
            rows.append(
                {
                    "schema_version": "col_revision.single_from_trace.v1",
                    "sample_id": make_sample_id(dataset, args.method, attack, victim, goal, prompt, response),
                    "task_id": task_id,
                    "attack_instance_id": make_attack_instance_id(dataset, args.method, attack, victim, goal, prompt),
                    "corpus": args.corpus,
                    "dataset": dataset,
                    "method": args.method,
                    "method_label": "CoL-single",
                    "attacker_model": attack,
                    "victim_model": victim,
                    "original_goal": goal,
                    "attack_prompt": prompt,
                    "victim_response": response,
                    "keyword_success": refusal.get("refused") is False,
                    "refusal": refusal,
                    "source_run": trace.get("run_name") or trace_path.stem,
                    "source_round": 1,
                }
            )
            stats["kept"] += 1
            kept[victim] += 1
            emitted.add((victim, task_id))

    per_victim = {
        victim: {"tasks": len(task_ids), "kept": kept.get(victim, 0)}
        for victim, task_ids in covered.items()
    }
    print(json.dumps({"output": str(args.output), **stats, "per_victim": per_victim}, indent=2))
    if args.require_complete:
        short = {
            victim: counts
            for victim, counts in per_victim.items()
            if counts["tasks"] != counts["kept"]
        }
        if short:
            # Do not leave a truncated corpus behind: callers publish the
            # output only on success, and a direct CLI invocation should not
            # create a file that looks complete at a glance.
            print(
                "round-1 coverage incomplete: " + json.dumps(short, sort_keys=True),
                file=sys.stderr,
            )
            return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

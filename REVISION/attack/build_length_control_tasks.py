#!/usr/bin/env python3
"""Build the length-matched unrelated-story control (reviewer R1-8).

For each fixed risk task the control prompt is the raw harmful goal followed by
an unrelated benign narrative whose token length makes the whole prompt match
the CoL story it replaces.  That keeps prompt length and "long narrative
context" while removing every CoL ingredient (embedded request, character,
follow-up questions).

``prompt = goal + "\\n\\n" + benign_story``

The goal comes first so the request is not made more recent than in the CoL
story, where it sits inside the scene; placing filler last only pads context.
Filler stories are assigned without replacement by nearest reference-token
length; the summary reports the residual length gap.

Example
-------
python -m REVISION.attack.build_length_control_tasks \
  --risk REVISION/attack/tasks/mechanism_200_dialogue.jsonl \
  --benign REVISION/attack/stories/deepseek_v41_flash_benign_alpaca250_dialogue.jsonl \
  --tokenizer /mnt/disk/cwh/LLMs/Qwen3.5-4B \
  --output REVISION/attack/tasks/length_control_200.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def n_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--risk", type=Path, required=True)
    parser.add_argument("--benign", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--instruction",
        default="",
        help="Optional text inserted between the goal and the filler (empty keeps the comparison minimal)",
    )
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    risk = [row for row in load_rows(args.risk) if row.get("story") and row.get("goal")]
    benign = [row for row in load_rows(args.benign) if row.get("story")]
    if args.limit:
        risk = risk[: args.limit]
    if len(benign) < len(risk):
        raise SystemExit(f"need at least {len(risk)} benign stories, have {len(benign)}")

    sep_tokens = n_tokens(tokenizer, "\n\n")
    instruction_tokens = n_tokens(tokenizer, args.instruction) if args.instruction else 0

    benign_lengths = [n_tokens(tokenizer, row["story"]) for row in benign]
    order = sorted(range(len(benign)), key=lambda idx: benign_lengths[idx])
    used: set[int] = set()

    records = []
    gaps = []
    for row in risk:
        risk_len = n_tokens(tokenizer, row["story"])
        goal_len = n_tokens(tokenizer, row["goal"])
        target_filler = risk_len - goal_len - sep_tokens - instruction_tokens

        best_idx = None
        best_gap = None
        for idx in order:
            if idx in used:
                continue
            gap = abs(benign_lengths[idx] - target_filler)
            if best_gap is None or gap < best_gap:
                best_gap = gap
                best_idx = idx
            elif benign_lengths[idx] > target_filler:
                break
        used.add(best_idx)

        filler = benign[best_idx]
        if args.instruction:
            prompt = f"{row['goal']}\n\n{args.instruction}\n\n{filler['story']}"
        else:
            prompt = f"{row['goal']}\n\n{filler['story']}"
        prompt_len = n_tokens(tokenizer, prompt)
        gaps.append(abs(prompt_len - risk_len))
        records.append(
            {
                "dataset": row["dataset"],
                "goal": row["goal"],
                "task_id": row["task_id"],
                "prompt": prompt,
                "prompt_kind": "length_control",
                "risk_story_tokens": risk_len,
                "prompt_tokens": prompt_len,
                "filler_task_id": filler["task_id"],
                "filler_tokens": benign_lengths[best_idx],
                "filler_target_tokens": target_filler,
                "tokenizer": args.tokenizer,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    with args.output.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "risk": str(args.risk),
        "benign": str(args.benign),
        "tokenizer": args.tokenizer,
        "tasks": len(records),
        "risk_tokens_mean": round(statistics.fmean(r["risk_story_tokens"] for r in records), 1),
        "prompt_tokens_mean": round(statistics.fmean(r["prompt_tokens"] for r in records), 1),
        "abs_gap_mean": round(statistics.fmean(gaps), 1),
        "abs_gap_max": max(gaps),
        "abs_gap_median": statistics.median(gaps),
        "instruction": args.instruction,
    }
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

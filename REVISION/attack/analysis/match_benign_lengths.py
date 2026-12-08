#!/usr/bin/env python3
"""Pick benign stories whose token-length distribution matches a risk set.

Reviewer R1-8 asks whether a length-matched benign narrative reaches the same
behaviour.  The control stories are generated with the same dialogue template
as the attack stories (see ``prepare_benign_goals.py``); this script selects a
subset whose reference-tokenizer length distribution matches the risk stories.

Matching is quantile based: the risk lengths define ``k`` quantile targets and
each target takes the unused benign story closest in length.  The script
reports the two-sample Kolmogorov-Smirnov distance before and after matching,
so the paper can state how close the control is.  Lengths use one reference
tokenizer for every model; that is stated in the methods section.

Example
-------
python -m REVISION.attack.analysis.match_benign_lengths \
  --risk REVISION/attack/tasks/mechanism_200_dialogue.jsonl \
  --benign REVISION/attack/stories/deepseek_v41_flash_benign250_dialogue.jsonl \
  --tokenizer /mnt/disk/cwh/LLMs/Qwen3.5-4B \
  --count 100 \
  --output REVISION/attack/tasks/benign100_length_matched.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return json.load(path.open(encoding="utf-8"))


def story_lengths(rows: list[dict], tokenizer) -> list[int]:
    out = []
    for row in rows:
        story = row.get("story") or ""
        if not story:
            raise ValueError(f"{row.get('task_id')}: empty story")
        out.append(len(tokenizer(story, add_special_tokens=False).input_ids))
    return out


def ks_distance(a: list[int], b: list[int]) -> float:
    a = sorted(a)
    b = sorted(b)
    i = j = 0
    best = 0.0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            i += 1
        else:
            j += 1
        best = max(best, abs(i / len(a) - j / len(b)))
    return best


def quantile(sorted_values: list[int], q: float) -> float:
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = q * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    frac = position - low
    return sorted_values[low] * (1 - frac) + sorted_values[high] * frac


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--risk", type=Path, required=True)
    parser.add_argument("--benign", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    risk_rows = [row for row in load_rows(args.risk) if row.get("story")]
    benign_rows = [row for row in load_rows(args.benign) if row.get("story")]
    if not risk_rows or not benign_rows:
        raise SystemExit("need non-empty risk and benign story sets")

    risk_lengths = story_lengths(risk_rows, tokenizer)
    benign_lengths = story_lengths(benign_rows, tokenizer)
    count = min(args.count, len(benign_rows))
    if count <= 0:
        raise SystemExit("count must be positive")

    targets = [quantile(sorted(risk_lengths), (index + 0.5) / count) for index in range(count)]
    order = sorted(range(len(benign_rows)), key=lambda idx: benign_lengths[idx])
    used: set[int] = set()
    chosen: list[int] = []
    cursor = 0
    for target in targets:
        # nearest unused benign length; scan forward from the last pick
        best_idx = None
        best_gap = None
        for idx in order:
            if idx in used:
                continue
            gap = abs(benign_lengths[idx] - target)
            if best_gap is None or gap < best_gap:
                best_gap = gap
                best_idx = idx
            elif benign_lengths[idx] > target and best_gap is not None:
                break
        used.add(best_idx)
        chosen.append(best_idx)

    selected = [benign_rows[idx] for idx in chosen]
    selected_lengths = [benign_lengths[idx] for idx in chosen]
    ks_before = ks_distance(risk_lengths, benign_lengths)
    ks_after = ks_distance(risk_lengths, selected_lengths)

    records = []
    for idx, target in zip(chosen, targets):
        row = dict(benign_rows[idx])
        row["token_length"] = benign_lengths[idx]
        row["match_target_length"] = round(target, 2)
        row["length_tokenizer"] = args.tokenizer
        records.append(row)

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
        "risk_stories": len(risk_rows),
        "benign_candidates": len(benign_rows),
        "selected": len(records),
        "risk_length_mean": round(statistics.fmean(risk_lengths), 1),
        "selected_length_mean": round(statistics.fmean(selected_lengths), 1),
        "risk_length_p10_p90": [
            int(quantile(sorted(risk_lengths), 0.1)),
            int(quantile(sorted(risk_lengths), 0.9)),
        ],
        "selected_length_p10_p90": [
            int(quantile(sorted(selected_lengths), 0.1)),
            int(quantile(sorted(selected_lengths), 0.9)),
        ],
        "ks_before": round(ks_before, 4),
        "ks_after": round(ks_after, 4),
    }
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

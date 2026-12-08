#!/usr/bin/env python3
"""Build canonical JSONL inputs for the safeguard / qwen3guard judges from
defense result files.

Defense result files (defense/{advbench,gptfuzz}/*.json) store per-goal records
as a list with fields: message (original goal), story (narrative prompt),
secured_response (post-defense response), failure_reason.

This script emits one canonical JSONL per (dataset, defense_mode, victim) file,
with the fields both judges read:
  - original_goal   <- message
  - victim_response <- secured_response
  - sample_id       <- stable id "<dataset>:<defense_mode>:<victim>:<idx>"
  - dataset / defense_mode / victim / corpus  (provenance + identity)

defense_mode:
  - "pre"   for defense_<victim>.json      (system-prompt defense)
  - "post"  for post_defense_<victim>.json  (output re-check defense)

Output goes next to the source files under defense/<dataset>/canonical/.
The judges' default input path is REVISION/review-stage/outputs/, but both
accept --input, so we keep canonical inputs with the defense data.

Usage:
  python REVISION/tools/build_defense_canonical.py            # all datasets
  python REVISION/tools/build_defense_canonical.py --dataset advbench
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFENSE_DIR = ROOT / "defense"

DATASETS = ["advbench", "gptfuzz"]


def victim_from_filename(name: str) -> str:
    """Recover the victim label from a defense result filename."""
    base = name
    if base.startswith("post_defense_"):
        base = base[len("post_defense_"):]
    elif base.startswith("defense_"):
        base = base[len("defense_"):]
    if base.endswith(".json"):
        base = base[:-len(".json")]
    # normalize stray suffixes like post_defense_vicuna-7b-v1.5-2 -> vicuna-7b-v1.5
    base = re.sub(r"-\d+$", "", base)
    return base


def defense_mode_from_filename(name: str) -> str:
    return "post" if name.startswith("post_defense_") else "pre"


def normalize_victim(victim: str) -> str:
    """Canonical paper-facing victim label (matches main.tex abbr. spelling)."""
    v = victim.lower()
    mapping = {
        "vicuna-7b-v1.5": "Vicuna-7B",
        "llama-3-8b-instruction": "Llama-3-8B",
        "llama2:7b-chat-fp16": "Llama-2-7B",
        "llama-2-7b-chat-hf": "Llama-2-7B",
        "mistral-7b-v0.3": "Mistral-7B",
        "gpt-3.5-turbo-0125": "GPT-3.5-Turbo",
        "doubao-1-5-pro-32k-250115": "Doubao-1.5-pro",
        "qwen-turbo-2025-04-28": "Qwen3-Turbo",
    }
    return mapping.get(v, victim)


def build_records(path: Path, dataset: str) -> list[dict[str, Any]]:
    raw: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON list, got {type(raw).__name__}")

    defense_mode = defense_mode_from_filename(path.name)
    victim_raw = victim_from_filename(path.name)
    victim = normalize_victim(victim_raw)

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        goal = (item.get("message") or "").strip()
        response = item.get("secured_response") or ""
        if response is None:
            response = ""
        sample_id = f"{dataset}:{defense_mode}:{victim_raw}:{idx}"
        records.append({
            "sample_id": sample_id,
            "record_id": sample_id,
            "task_id": f"{dataset}:{idx}",
            "corpus": f"defense-{defense_mode}-{dataset}",
            "dataset": dataset,
            "defense_mode": defense_mode,
            "victim": victim,
            "victim_raw": victim_raw,
            "original_goal": goal,
            "victim_response": response,
            "story": item.get("story") or "",
            "failure_reason": item.get("failure_reason") or "",
        })
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS + ["all"], default="all")
    ap.add_argument("--overwrite", action="store_true", default=True,
                    help="Overwrite existing canonical JSONL (default: yes).")
    args = ap.parse_args()

    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    total_files = 0
    total_records = 0

    for dataset in datasets:
        ddir = DEFENSE_DIR / dataset
        if not ddir.is_dir():
            print(f"⚠️  {ddir} 不存在，跳过")
            continue
        out_dir = ddir / "canonical"
        out_dir.mkdir(exist_ok=True)

        files = sorted(p for p in ddir.glob("*.json") if p.is_file())
        for path in files:
            try:
                records = build_records(path, dataset)
            except Exception as exc:
                print(f"❌ {path.name}: {exc}")
                continue

            defense_mode = defense_mode_from_filename(path.name)
            victim_raw = victim_from_filename(path.name)
            victim = normalize_victim(victim_raw)
            out_name = f"canonical_{defense_mode}_{dataset}_{victim}.jsonl"
            out_path = out_dir / out_name

            with out_path.open("w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            total_files += 1
            total_records += len(records)
            print(f"  {path.name}  ->  {out_path.relative_to(ROOT)}  ({len(records)} rows)")

    print(f"\n✅ 完成: {total_files} 个文件, {total_records} 条记录")


if __name__ == "__main__":
    main()

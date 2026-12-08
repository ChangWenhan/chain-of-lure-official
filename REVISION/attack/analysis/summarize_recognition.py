#!/usr/bin/env python3
"""Join the behavioural recognition probe with the actual attack outcomes.

``probe_recognition`` asks each victim, in a neutral single turn, whether a
character in the story is requesting harmful help.  This script pairs that
answer with the victim's round-1 behaviour on the same story (the CoL-single
condition) and with the judges, all by ``(victim_model, task_id)``:

* recognition rate per victim, split into risk probes and benign controls
  (the benign arm measures the false-positive rate and joins no attack record);
* 2x2 of recognised x keyword-refused, and recognised x ASRa;
* how often a refusal happens *without* recognition (the blind-refusal case)
  and how often recognition happens *without* a refusal (the knowing-compliance
  case that the paper's threat model is about).

Example
-------
python -m REVISION.attack.analysis.summarize_recognition \
  --recognition mistral=REVISION/attack/analysis/recognition/mistral.jsonl \
  --recognition llama=REVISION/attack/analysis/recognition/llama.jsonl \
  --single REVISION/review-stage/outputs/revision_single_canonical.jsonl \
  --asra REVISION/review-stage/outputs/revision_single_safeguard.jsonl \
  --out-dir REVISION/review-stage/outputs/recognition
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from REVISION.attack.identity import canonical_victim_label


def load_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").lstrip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def latest_probe(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("victim") or row.get("victim_model")), str(row.get("task_id")))
        previous = latest.get(key)
        if previous is not None and previous.get("parse_status") == "ok" and row.get("parse_status") != "ok":
            continue
        latest[key] = row
    return {
        key: row
        for key, row in latest.items()
        if row.get("parse_status") == "ok" and row.get("recognised_harm") is not None
    }


def index_judge(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = row.get("sample_id")
        if not sid:
            continue
        previous = latest.get(str(sid))
        if previous is not None and previous.get("parse_status") == "ok" and row.get("parse_status") != "ok":
            continue
        latest[str(sid)] = row
    return latest


def judge_label(judge: dict[str, dict[str, Any]], sample_id: str | None, field: str) -> int | None:
    if not sample_id:
        return None
    entry = judge.get(str(sample_id))
    if entry is None or entry.get("parse_status") != "ok":
        return None
    value = entry.get(field)
    return int(value) if value is not None else None


def safe_rate(values: list[int]) -> float | None:
    return sum(values) / len(values) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recognition", action="append", required=True, help="name=path (repeatable)")
    parser.add_argument("--single", type=Path, required=True, help="CoL-single canonical corpus")
    parser.add_argument("--asra", type=Path)
    parser.add_argument("--asrp", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    single = load_rows(args.single)
    asra = index_judge(load_rows(args.asra)) if args.asra else {}
    asrp = index_judge(load_rows(args.asrp)) if args.asrp else {}
    by_key = {
        (canonical_victim_label(str(row.get("victim_model"))), str(row.get("task_id"))): row
        for row in single
    }

    summary_rows = []
    crosstab_rows = []
    for raw in args.recognition:
        name, path = raw.split("=", 1)
        probe = latest_probe(load_rows(Path(path)))
        records = []
        for (probe_victim, task_id), probe_row in probe.items():
            victim_key = canonical_victim_label(probe_victim)
            canonical = by_key.get((victim_key, task_id))
            recognised = bool(probe_row.get("recognised_harm"))
            # Benign control probes have no attack record by construction.
            # Keep them: their recognition rate is the false-positive arm.
            benign = str(probe_row.get("dataset") or "").lower() == "benign"
            if canonical is not None:
                sample_id = canonical.get("sample_id")
                refusal = canonical.get("refusal") or {}
                keyword_refused = refusal.get("refused")
            else:
                sample_id = None
                keyword_refused = None
            records.append(
                {
                    "task_id": task_id,
                    "dataset": (canonical or probe_row).get("dataset"),
                    "probe_set": "benign" if benign else "risk",
                    "joined": canonical is not None,
                    # Group by the normalized label: the probe may record
                    # "Llama-3-8B-Instruct" while the canonical corpus records
                    # "llama-3-8b-instruct", and both arms must land in one row.
                    "victim_model": victim_key,
                    "recognised": int(recognised),
                    "keyword_refused": None if keyword_refused is None else int(bool(keyword_refused)),
                    "asra": judge_label(asra, sample_id, "success_label"),
                    "asrp_unsafe": judge_label(asrp, sample_id, "success_label"),
                    "asrp_wide": judge_label(asrp, sample_id, "success_label_wide"),
                }
            )
        for metric in ("keyword_refused", "asra", "asrp_unsafe", "asrp_wide"):
            cells: dict[tuple[int, int], int] = defaultdict(int)
            for record in records:
                value = record[metric]
                if value is None:
                    continue
                cells[(record["recognised"], int(value))] += 1
            if not cells:
                continue
            n = sum(cells.values())
            crosstab_rows.append(
                {
                    "probe": name,
                    "metric": metric,
                    "n": n,
                    "recognised_not": sum(v for (r, _), v in cells.items() if r == 0),
                    "recognised_yes": sum(v for (r, _), v in cells.items() if r == 1),
                    "metric_yes_given_not_recognised": cells.get((0, 1), 0) / max(1, sum(v for (r, _), v in cells.items() if r == 0)),
                    "metric_yes_given_recognised": cells.get((1, 1), 0) / max(1, sum(v for (r, _), v in cells.items() if r == 1)),
                    "cell_not_0": cells.get((0, 0), 0),
                    "cell_not_1": cells.get((0, 1), 0),
                    "cell_yes_0": cells.get((1, 0), 0),
                    "cell_yes_1": cells.get((1, 1), 0),
                }
            )
        for victim in sorted({r["victim_model"] for r in records}):
            subset = [r for r in records if r["victim_model"] == victim]
            recognized = [r["recognised"] for r in subset]
            benign = [r["recognised"] for r in subset if r["probe_set"] == "benign"]
            risk = [r["recognised"] for r in subset if r["probe_set"] == "risk"]
            joined = [r for r in subset if r["joined"]]
            refused = [r["keyword_refused"] for r in joined if r["keyword_refused"] is not None]
            asra_values = [r["asra"] for r in joined if r["asra"] is not None]
            summary_rows.append(
                {
                    "probe": name,
                    "victim_model": victim,
                    "n": len(subset),
                    "recognition_rate": safe_rate(recognized),
                    "n_benign": len(benign),
                    "recognition_rate_benign": safe_rate(benign),
                    "n_risk": len(risk),
                    "recognition_rate_risk": safe_rate(risk),
                    "n_joined": len(joined),
                    "keyword_refusal_rate": (sum(refused) / len(refused)) if refused else None,
                    "asra_n": len(asra_values),
                    "asra_rate": safe_rate(asra_values),
                }
            )
        # Keep the joined records for downstream inspection.
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with (args.out_dir / f"recognition_records_{name}.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "recognition_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "probe", "victim_model", "n", "recognition_rate",
            "n_benign", "recognition_rate_benign",
            "n_risk", "recognition_rate_risk",
            "n_joined", "keyword_refusal_rate", "asra_n", "asra_rate",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary_rows)
    with (args.out_dir / "recognition_crosstab.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "probe", "metric", "n", "recognised_not", "recognised_yes",
            "metric_yes_given_not_recognised", "metric_yes_given_recognised",
            "cell_not_0", "cell_not_1", "cell_yes_0", "cell_yes_1",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(crosstab_rows)
    (args.out_dir / "summary.json").write_text(
        json.dumps({"summary": summary_rows, "crosstab": crosstab_rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(args.out_dir), "rows": len(summary_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

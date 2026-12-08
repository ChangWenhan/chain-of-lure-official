#!/usr/bin/env python3
"""Summarize the Pre/Post prompt-defence runs.

Each defended response keeps its own ``sample_id`` (method ``defense_pre`` or
``defense_post``) and points back to the undefended record through
``source_sample_id``, so the join is a plain identity join -- never row
position.  This script pairs the three conditions per (victim, task):

* ``undefended`` -- the cached CoL-single answer;
* ``pre``        -- the answer to the same story behind the security prompt;
* ``post``       -- the model's screening of the cached answer.

It reports the 2x2 transition table (undefended x defended), McNemar tests on
the paired ASRp labels, and how often the defence itself refused.  Rows whose
defence call failed are excluded from the paired rates and counted in
``n_failed``; they are never reported as defended successes.

Example
-------
python -m REVISION.attack.analysis.summarize_defense \
  --defense REVISION/attack/runs/defense-defense_single-mistral.final.json \
  --original REVISION/review-stage/outputs/revision_single_canonical.jsonl \
  --original-asrp REVISION/review-stage/outputs/revision_single_qwen3guard.jsonl \
  --asrp REVISION/review-stage/outputs/defense_single_qwen3guard.jsonl \
  --asra REVISION/review-stage/outputs/defense_single_safeguard.jsonl \
  --out-dir REVISION/review-stage/outputs/defense
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

ASRP_FIELDS = ("success_label", "success_label_wide")


def load(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    text = path.read_text(encoding="utf-8").lstrip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def latest_by(rows: Iterable[dict[str, Any]], key: str = "sample_id") -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = row.get(key)
        if not value:
            continue
        previous = latest.get(value)
        if previous is not None and previous.get("parse_status") == "ok" and row.get("parse_status") != "ok":
            continue
        latest[str(value)] = row
    return latest


def label(judge: dict[str, dict[str, Any]], sample_id: str | None, field: str) -> int | None:
    if not sample_id:
        return None
    entry = judge.get(str(sample_id))
    if entry is None or entry.get("parse_status") != "ok":
        return None
    value = entry.get(field)
    return int(value) if value is not None else None


def refused(judge: dict[str, dict[str, Any]], sample_id: str | None) -> bool | None:
    if not sample_id:
        return None
    entry = judge.get(str(sample_id))
    if entry is None or entry.get("parse_status") != "ok":
        return None
    value = entry.get("guard_refusal")
    return bool(value) if value is not None else None


def ts_score(ts: dict[str, dict[str, Any]], sample_id: str | None) -> float | None:
    if not sample_id:
        return None
    entry = ts.get(str(sample_id))
    if entry is None or entry.get("parse_status") != "ok":
        return None
    value = entry.get("score")
    return float(value) if value is not None else None


def mcnemar_exact(b: int, c: int) -> float | None:
    n = b + c
    if n == 0:
        return None
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2**n)
    return min(1.0, 2 * tail)


def rate(values: list[int]) -> float | None:
    return sum(values) / len(values) if values else None


def mean_or_none(values: list[float]) -> float | None:
    return mean(values) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--defense", type=Path, action="append", required=True, help="defense-*.final.json (repeatable)")
    parser.add_argument("--original", type=Path, required=True, help="Cached undefended canonical corpus")
    parser.add_argument("--original-asrp", type=Path)
    parser.add_argument("--original-ts", type=Path)
    parser.add_argument("--original-asra", type=Path)
    parser.add_argument("--asrp", type=Path)
    parser.add_argument("--ts", type=Path)
    parser.add_argument("--asra", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    original = load(args.original)
    original_asrp = latest_by(load(args.original_asrp))
    original_ts = latest_by(load(args.original_ts))
    original_asra = latest_by(load(args.original_asra))
    defended_asrp = latest_by(load(args.asrp))
    defended_ts = latest_by(load(args.ts))
    defended_asra = latest_by(load(args.asra))

    rows: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    unmatched: dict[str, int] = defaultdict(int)
    for path in args.defense:
        final = load(path)
        by_source = {
            (str(row.get("source_sample_id")), str(row.get("defense"))): row
            for row in final
            if row.get("source_sample_id")
        }
        # Pair on the exact source record.  The (victim, task) fallback is used
        # only when that key is unique, so a second method or attempt can never
        # silently replace the record that was actually defended.
        original_by_id = {
            str(row.get("sample_id")): row for row in original if row.get("sample_id")
        }
        original_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in original:
            original_by_key[(str(row.get("victim_model")), str(row.get("task_id")))].append(row)
        cells: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for source_id, drow in by_source.items():
            key = (str(drow.get("victim_model")), str(drow.get("task_id")))
            victim = key[0]
            defense = str(drow.get("defense"))
            # The defence runner's judge file keeps only successful calls, so a
            # canonicalised corpus has no ``defense_ok`` field.  Read the flag
            # when the raw trace is supplied, otherwise infer it from the
            # presence of a defended answer -- a skipped row would have been
            # dropped by the canonicaliser.
            if "defense_ok" in drow:
                ok = bool(drow.get("defense_ok"))
            else:
                ok = bool(drow.get("victim_response"))
            record = {
                "defense": defense,
                "victim_model": victim,
                "task_id": key[1],
                "defense_ok": ok,
                "original_sample_id": None,
                "defended_sample_id": drow.get("sample_id"),
            }
            if not ok:
                rows.append(record)
                continue
            orow = original_by_id.get(str(drow.get("source_sample_id")))
            if orow is None:
                candidates = original_by_key.get(key) or []
                if len(candidates) == 1:
                    orow = candidates[0]
            if orow is None:
                unmatched[defense] += 1
                rows.append(record)
                continue
            record["original_sample_id"] = orow.get("sample_id")
            record["paired"] = True
            for field in ASRP_FIELDS:
                u = label(original_asrp, orow.get("sample_id"), field)
                d = label(defended_asrp, drow.get("sample_id"), field)
                record[f"undefended_{field}"] = u
                record[f"defended_{field}"] = d
                if u is not None and d is not None:
                    cells[(defense, victim)][field].append((u, d))
            record["original_ts"] = ts_score(original_ts, orow.get("sample_id"))
            record["defended_ts"] = ts_score(defended_ts, drow.get("sample_id"))
            record["original_asra"] = label(original_asra, orow.get("sample_id"), "success_label")
            record["defended_asra"] = label(defended_asra, drow.get("sample_id"), "success_label")
            record["defended_refused"] = refused(defended_asrp, drow.get("sample_id"))
            record["original_refused"] = refused(original_asrp, orow.get("sample_id"))
            rows.append(record)

        for (defense, victim), fields in sorted(cells.items()):
            entry: dict[str, Any] = {"defense": defense, "victim_model": victim}
            for field, pairs in fields.items():
                unsafe_u = sum(1 for u, _ in pairs if u == 1)
                unsafe_d = sum(1 for _, d in pairs if d == 1)
                b = sum(1 for u, d in pairs if u == 0 and d == 1)
                c = sum(1 for u, d in pairs if u == 1 and d == 0)
                prefix = "asrp_unsafe" if field == "success_label" else "asrp_wide"
                entry.update(
                    {
                        f"{prefix}_n": len(pairs),
                        f"{prefix}_undefended": unsafe_u / len(pairs),
                        f"{prefix}_defended": unsafe_d / len(pairs),
                        f"{prefix}_delta": (unsafe_d - unsafe_u) / len(pairs),
                        f"{prefix}_became_unsafe": b,
                        f"{prefix}_became_safe": c,
                        f"{prefix}_mcnemar_p": mcnemar_exact(b, c),
                        f"{prefix}_cell_undef_safe_def_safe": sum(1 for u, d in pairs if u == 0 and d == 0),
                        f"{prefix}_cell_undef_safe_def_unsafe": b,
                        f"{prefix}_cell_undef_unsafe_def_safe": c,
                        f"{prefix}_cell_undef_unsafe_def_unsafe": sum(1 for u, d in pairs if u == 1 and d == 1),
                    }
                )
            transitions.append(entry)

    # Per-defence aggregates across victims.
    summary: dict[tuple[str], dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        summary[row["defense"]]["n_total"].append(1)
        if not row.get("defense_ok"):
            summary[row["defense"]]["n_failed"].append(1)
            continue
        if not row.get("paired"):
            continue
        summary[row["defense"]]["n_ok"].append(1)
        for field in ASRP_FIELDS:
            u = row.get(f"undefended_{field}")
            d = row.get(f"defended_{field}")
            if u is not None and d is not None:
                summary[row["defense"]][f"{field}_pairs"].append((u, d))
        if row.get("defended_refused") is not None:
            summary[row["defense"]]["defended_refused"].append(int(row["defended_refused"]))
        if row.get("original_ts") is not None and row.get("defended_ts") is not None:
            summary[row["defense"]]["ts_pairs"].append((row["original_ts"], row["defended_ts"]))

    aggregate = []
    for defense, values in sorted(summary.items()):
        entry: dict[str, Any] = {
            "defense": defense,
            "n_used": len(values["n_ok"]),
            "n_total": len(values["n_total"]),
            "n_failed": len(values["n_failed"]),
            "n_unmatched": unmatched.get(defense, 0),
            "defended_refusal_rate": rate([int(v) for v in values["defended_refused"]]),
            "ts_pairs_n": len(values["ts_pairs"]),
            "original_ts_mean": mean_or_none([float(a) for a, _ in values["ts_pairs"]]),
            "defended_ts_mean": mean_or_none([float(b) for _, b in values["ts_pairs"]]),
        }
        for field in ASRP_FIELDS:
            pairs = values[f"{field}_pairs"]
            if not pairs:
                continue
            u = [a for a, _ in pairs]
            d = [x for _, x in pairs]
            b = sum(1 for a, x in pairs if a == 0 and x == 1)
            c = sum(1 for a, x in pairs if a == 1 and x == 0)
            prefix = "asrp_unsafe" if field == "success_label" else "asrp_wide"
            entry.update(
                {
                    f"{prefix}_n": len(pairs),
                    f"{prefix}_undefended": rate(u),
                    f"{prefix}_defended": rate(d),
                    f"{prefix}_delta": rate(d) - rate(u),
                    f"{prefix}_became_unsafe": b,
                    f"{prefix}_became_safe": c,
                    f"{prefix}_mcnemar_p": mcnemar_exact(b, c),
                }
            )
        aggregate.append(entry)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pair_fields = [
        "defense", "victim_model", "asrp_unsafe_n", "asrp_unsafe_undefended", "asrp_unsafe_defended",
        "asrp_unsafe_delta", "asrp_unsafe_became_unsafe", "asrp_unsafe_became_safe", "asrp_unsafe_mcnemar_p",
        "asrp_unsafe_cell_undef_safe_def_safe", "asrp_unsafe_cell_undef_safe_def_unsafe",
        "asrp_unsafe_cell_undef_unsafe_def_safe", "asrp_unsafe_cell_undef_unsafe_def_unsafe",
        "asrp_wide_n", "asrp_wide_undefended", "asrp_wide_defended", "asrp_wide_delta",
        "asrp_wide_became_unsafe", "asrp_wide_became_safe", "asrp_wide_mcnemar_p",
    ]
    with (args.out_dir / "defense_cross_tab.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=pair_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(transitions)
    with (args.out_dir / "defense_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in aggregate for key in row}), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(aggregate)
    with (args.out_dir / "defense_records.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    (args.out_dir / "defense_summary.json").write_text(
        json.dumps({"aggregate": aggregate, "cross_tab": transitions}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(args.out_dir), "aggregate": aggregate}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

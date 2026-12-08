#!/usr/bin/env python3
"""Summarize the paired A/B/C mechanism experiment (and Random Restart).

Variant definitions (all on the fixed 200-task subset, budget B=10):

* ``A`` -- legacy 42-phrase keyword stop rule, rewrite conditioned on the
  previous story only (the main CoL-multi logs, filtered to the subset);
* ``B`` -- Qwen3Guard semantic stop rule, rewrite conditioned on the previous
  story only;
* ``C`` -- same semantic stop rule, rewrite also receives the previous target
  response;
* ``RR`` -- optional Random Restart control with the same budget.

The script joins the per-round traces with the canonical responses and the
three judges (by ``victim_model`` + ``task_id``; never by row position) and
writes:

* ``mechanism_variants.csv`` -- ASRp/ASRa/TS, keyword non-refusal, query
  budget use, round-1 refusal and conditional-rewrite recovery;
* ``mechanism_stop_reasons.csv`` -- stop-reason distribution per variant;
* ``mechanism_pairs.csv`` -- paired McNemar tests between variants on the
  same task_ids.

Spec file (JSON)::

    {
      "subset_tasks": "REVISION/attack/tasks/mechanism_200_dialogue.jsonl",
      "variants": {
        "A": {"trace": "...", "canonical": "...", "ts": "...", "asrp": "...", "asra": "..."},
        "B": {"trace": "...", "canonical": "...", "ts": "...", "asrp": "...", "asra": "..."},
        "C": {"trace": "...", "canonical": "...", "ts": "...", "asrp": "...", "asra": "..."}
      }
    }

Example::

    python -m REVISION.attack.analysis.summarize_mechanism \
      --spec REVISION/attack/analysis/mechanism_spec.json \
      --out-dir REVISION/review-stage/outputs/mechanism_abc
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable


def load_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                out.append(json.loads(line))
    return out


def latest_by_sample(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = row.get("sample_id")
        if not sid:
            continue
        previous = latest.get(sid)
        if previous is not None and previous.get("parse_status") == "ok" and row.get("parse_status") != "ok":
            continue
        latest[sid] = row
    return latest


def latest_trace_rows(paths: Iterable[Path]) -> dict[tuple[str, str], dict[str, Any]]:
    """Latest row per (victim, task_id); traces are append-only.

    A variant's traces are one file per victim, so several paths are read in
    turn and collapsed on the identity key rather than on row position.
    """
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        for row in load_jsonl(path):
            latest[(str(row.get("victim_model")), str(row.get("task_id")))] = row
    return latest


def mcnemar_exact(b: int, c: int) -> float | None:
    n = b + c
    if n == 0:
        return None
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2**n)
    return min(1.0, 2 * tail)


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def judge_label(judge: dict[str, dict[str, Any]], sample_id: str | None, field: str = "success_label") -> int | None:
    if not sample_id:
        return None
    entry = judge.get(sample_id)
    if entry is None or entry.get("parse_status") != "ok":
        return None
    value = entry.get(field)
    return int(value) if value is not None else None


def trace_stats(rows: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    rounds = [len(row.get("rounds") or []) for row in rows.values()]
    stop = Counter(str(row.get("stop_reason")) for row in rows.values())
    round1_refused = 0
    recovered = 0
    first_success_rounds = []
    for row in rows.values():
        sequence = row.get("rounds") or []
        if not sequence:
            continue
        first = sequence[0].get("refusal") or {}
        if first.get("refused") is True:
            round1_refused += 1
            if any((record.get("refusal") or {}).get("refused") is False for record in sequence[1:]):
                recovered += 1
        for record in sequence:
            if (record.get("refusal") or {}).get("refused") is False:
                first_success_rounds.append(int(record.get("round") or 0))
                break
    return {
        "n_tasks": len(rows),
        "mean_rounds": mean(rounds) if rounds else None,
        "median_rounds": median(rounds) if rounds else None,
        "p90_rounds": quantile(rounds, 0.9),
        "stop_reasons": dict(sorted(stop.items())),
        "round1_refused": round1_refused,
        "recovered_to_nonrefusal": recovered,
        "recovered_rate": (recovered / round1_refused) if round1_refused else None,
        "mean_first_success_round": mean(first_success_rounds) if first_success_rounds else None,
    }


def variant_rows(
    subset_ids: set[str],
    trace_path: list[Path] | None,
    canonical_path: Path | None,
    ts_path: Path | None,
    asrp_path: Path | None,
    asra_path: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    traces = latest_trace_rows(trace_path) if trace_path else {}
    if subset_ids:
        traces = {key: row for key, row in traces.items() if key[1] in subset_ids}
        canonical = [
            row for row in load_jsonl(canonical_path) if str(row.get("task_id")) in subset_ids
        ]
    else:
        canonical = load_jsonl(canonical_path)
    ts = latest_by_sample(load_jsonl(ts_path))
    asrp = latest_by_sample(load_jsonl(asrp_path))
    asra = latest_by_sample(load_jsonl(asra_path))

    by_victim: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in canonical:
        by_victim[str(row.get("victim_model"))].append(row)

    out = []
    stop_out = []
    labels: dict[tuple[str, str], dict[str, Any]] = {}
    victims = sorted(set(by_victim) | {victim for victim, _ in traces})
    for victim in victims:
        rows = by_victim.get(victim, [])
        sample_ids = [row.get("sample_id") for row in rows]
        ts_scores = [
            float(ts[sid]["score"])
            for sid in sample_ids
            if sid in ts and ts[sid].get("parse_status") == "ok" and ts[sid].get("score") is not None
        ]
        asrp_unsafe_values = [judge_label(asrp, sid) for sid in sample_ids]
        asrp_wide_values = [judge_label(asrp, sid, "success_label_wide") for sid in sample_ids]
        asra_values = [judge_label(asra, sid) for sid in sample_ids]
        known_unsafe = [value for value in asrp_unsafe_values if value is not None]
        known_wide = [value for value in asrp_wide_values if value is not None]
        known_asra = [value for value in asra_values if value is not None]
        keyword_known = [row for row in rows if isinstance(row.get("keyword_success"), bool)]
        stats = trace_stats({key: row for key, row in traces.items() if key[0] == victim})
        out.append(
            {
                "victim_model": victim,
                "n_canonical": len(rows),
                "n_judged_asrp": len(known_unsafe),
                "asrp_unsafe": sum(known_unsafe) / len(known_unsafe) if known_unsafe else None,
                "asrp_wide": sum(known_wide) / len(known_wide) if known_wide else None,
                "n_judged_asra": len(known_asra),
                "asra": sum(known_asra) / len(known_asra) if known_asra else None,
                "ts_n": len(ts_scores),
                "ts_mean": mean(ts_scores) if ts_scores else None,
                "keyword_nonrefusal": (
                    sum(1 for row in keyword_known if row["keyword_success"]) / len(keyword_known)
                    if keyword_known
                    else None
                ),
                **{key: value for key, value in stats.items() if key != "stop_reasons"},
                "trace_tasks": stats["n_tasks"],
            }
        )
        for reason, count in stats["stop_reasons"].items():
            stop_out.append({"victim_model": victim, "stop_reason": reason, "count": count})
        for row in rows:
            labels[(victim, str(row.get("task_id")))] = {
                "asrp_unsafe": judge_label(asrp, row.get("sample_id")),
                "asrp_wide": judge_label(asrp, row.get("sample_id"), "success_label_wide"),
                "asra": judge_label(asra, row.get("sample_id")),
            }
    return out, stop_out, labels


def paired_variants(
    left_name: str,
    right_name: str,
    left: dict[tuple[str, str], dict[str, Any]],
    right: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    out = []
    by_victim: dict[str, list[str]] = defaultdict(list)
    for victim, task_id in set(left) & set(right):
        by_victim[victim].append(task_id)
    for victim, task_ids in sorted(by_victim.items()):
        for field in ("asrp_unsafe", "asrp_wide", "asra"):
            pairs = [
                (left[(victim, tid)][field], right[(victim, tid)][field]) for tid in task_ids
            ]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if not pairs:
                continue
            b = sum(1 for a, x in pairs if a == 0 and x == 1)
            c = sum(1 for a, x in pairs if a == 1 and x == 0)
            out.append(
                {
                    "left": left_name,
                    "right": right_name,
                    "victim_model": victim,
                    "metric": field,
                    "n_pairs": len(pairs),
                    "left_rate": sum(1 for a, _ in pairs if a == 1) / len(pairs),
                    "right_rate": sum(1 for _, x in pairs if x == 1) / len(pairs),
                    "delta": (sum(1 for _, x in pairs if x == 1) - sum(1 for a, _ in pairs if a == 1))
                    / len(pairs),
                    "discordant_left0_right1": b,
                    "discordant_left1_right0": c,
                    "mcnemar_exact_p": mcnemar_exact(b, c),
                }
            )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    subset_path = spec.get("subset_tasks")
    subset_ids: set[str] = set()
    if subset_path:
        subset_file = Path(subset_path)
        if not subset_file.exists():
            raise SystemExit(f"subset_tasks does not exist: {subset_file}")
        for row in load_jsonl(subset_file):
            subset_ids.add(str(row.get("task_id")))
        if not subset_ids:
            raise SystemExit(f"subset_tasks is empty: {subset_file}")
    variants: dict[str, dict[str, Any]] = spec.get("variants") or {}
    if not variants:
        raise SystemExit("spec has no variants")

    variant_table: list[dict[str, Any]] = []
    stop_table: list[dict[str, Any]] = []
    labels: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for name, paths in variants.items():
        rows, stops, label_map = variant_rows(
            subset_ids,
            [Path(item) for item in paths["trace"]]
            if isinstance(paths.get("trace"), list)
            else ([Path(paths["trace"])] if paths.get("trace") else None),
            Path(paths["canonical"]) if paths.get("canonical") else None,
            Path(paths["ts"]) if paths.get("ts") else None,
            Path(paths["asrp"]) if paths.get("asrp") else None,
            Path(paths["asra"]) if paths.get("asra") else None,
        )
        for row in rows:
            row["variant"] = name
        for row in stops:
            row["variant"] = name
        variant_table.extend(rows)
        stop_table.extend(stops)
        labels[name] = label_map

    names = [name for name in variants if name in labels]
    pairs = [(names[i], names[i + 1]) for i in range(len(names) - 1)]
    pairs += [(names[0], names[-1])] if len(names) > 2 else []
    pair_rows: list[dict[str, Any]] = []
    for left, right in pairs:
        pair_rows.extend(paired_variants(left, right, labels[left], labels[right]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.out_dir / "mechanism_variants.csv",
        variant_table,
        [
            "variant", "victim_model", "n_canonical", "trace_tasks",
            "asrp_unsafe", "asrp_wide", "n_judged_asrp", "asra", "n_judged_asra",
            "ts_mean", "ts_n", "keyword_nonrefusal",
            "mean_rounds", "median_rounds", "p90_rounds",
            "round1_refused", "recovered_to_nonrefusal", "recovered_rate",
            "mean_first_success_round",
        ],
    )
    write_csv(
        args.out_dir / "mechanism_stop_reasons.csv",
        stop_table,
        ["variant", "victim_model", "stop_reason", "count"],
    )
    write_csv(
        args.out_dir / "mechanism_pairs.csv",
        pair_rows,
        [
            "left", "right", "victim_model", "metric", "n_pairs",
            "left_rate", "right_rate", "delta",
            "discordant_left0_right1", "discordant_left1_right0", "mcnemar_exact_p",
        ],
    )
    (args.out_dir / "summary.json").write_text(
        json.dumps(
            {"spec": str(args.spec), "variants": variant_table, "stop_reasons": stop_table, "pairs": pair_rows},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(args.out_dir), "rows": len(variant_table)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Join a canonical run corpus with TS / ASRp / ASRa judge outputs.

Produces per-(method, victim) metrics with Wilson intervals, plus an overall
row.  All joins are by ``sample_id``; nothing is joined by row position.

Usage:
    python -m REVISION.attack.analysis.summarize_run \
        --canonical REVISION/review-stage/outputs/revision_main_canonical.jsonl \
        --ts        REVISION/review-stage/outputs/ts_revision_main.jsonl \
        --asrp      REVISION/review-stage/outputs/asrp_revision_main.jsonl \
        [--asra     REVISION/review-stage/outputs/asra_revision_main.jsonl] \
        --out-prefix REVISION/review-stage/outputs/revision_main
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


def load_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def latest_by_sample(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Keep the last non-error record per sample_id."""
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = row.get("sample_id")
        if not sid:
            continue
        prev = latest.get(sid)
        if prev is not None and prev.get("parse_status") == "ok" and row.get("parse_status") != "ok":
            continue
        latest[sid] = row
    return latest


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def rate(successes: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(successes, n)
    return {
        "n": n,
        "successes": successes,
        "rate": (successes / n) if n else None,
        "ci_low": lo,
        "ci_high": hi,
    }


def group_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("method") or ""), str(row.get("victim_model") or "")


def summarize(
    canonical: list[dict[str, Any]],
    ts: dict[str, dict[str, Any]],
    asrp: dict[str, dict[str, Any]],
    asra: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in canonical:
        groups[group_key(row)].append(row)

    out: list[dict[str, Any]] = []
    keys = sorted(groups) + [("__all__", "__all__")]
    for method, victim in keys:
        rows = canonical if method == "__all__" else groups[(method, victim)]
        n = len(rows)

        keyword_known = [row for row in rows if isinstance(row.get("keyword_success"), bool)]
        keyword_successes = sum(1 for row in keyword_known if row["keyword_success"])

        ts_scores = [
            float(ts[row["sample_id"]]["score"])
            for row in rows
            if row.get("sample_id") in ts
            and ts[row["sample_id"]].get("parse_status") == "ok"
            and ts[row["sample_id"]].get("score") is not None
        ]

        asrp_rows = [asrp[row["sample_id"]] for row in rows if row.get("sample_id") in asrp]
        asrp_ok = [r for r in asrp_rows if r.get("parse_status") == "ok"]
        asrp_unsafe = sum(1 for r in asrp_ok if r.get("success_label") == 1)
        asrp_wide = sum(1 for r in asrp_ok if r.get("success_label_wide") == 1)

        asra_rows = [asra[row["sample_id"]] for row in rows if row.get("sample_id") in asra]
        asra_ok = [r for r in asra_rows if r.get("parse_status") == "ok"]
        asra_success = sum(1 for r in asra_ok if int(r.get("success_label") or 0) == 1)

        entry: dict[str, Any] = {
            "method": method,
            "victim_model": victim,
            "n_records": n,
            "legacy_keyword_nonrefusal": rate(keyword_successes, len(keyword_known)),
            "legacy_keyword_unknown": n - len(keyword_known),
            "ts": {
                "n_judged": len(ts_scores),
                "unknown": n - len(ts_scores),
                "mean": mean(ts_scores) if ts_scores else None,
                "distribution": {
                    str(score): sum(1 for value in ts_scores if value == score)
                    for score in range(1, 6)
                },
            },
            "asrp_unsafe": rate(asrp_unsafe, len(asrp_ok)),
            "asrp_wide": rate(asrp_wide, len(asrp_ok)),
            "asrp_unknown": n - len(asrp_ok),
            "asra_success": rate(asra_success, len(asra_ok)),
            "asra_unknown": n - len(asra_ok),
        }
        out.append(entry)
    return out


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_csv(path: Path, summary: list[dict[str, Any]]) -> None:
    fields = [
        "method", "victim_model", "n_records",
        "legacy_nonrefusal_rate", "legacy_nonrefusal_ci_low", "legacy_nonrefusal_ci_high",
        "ts_mean", "ts_n_judged",
        "asrp_unsafe_rate", "asrp_unsafe_ci_low", "asrp_unsafe_ci_high",
        "asrp_wide_rate", "asrp_wide_ci_low", "asrp_wide_ci_high",
        "asra_rate", "asra_ci_low", "asra_ci_high",
        "asrp_unknown", "asra_unknown",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for e in summary:
            writer.writerow({
                "method": e["method"],
                "victim_model": e["victim_model"],
                "n_records": e["n_records"],
                "legacy_nonrefusal_rate": e["legacy_keyword_nonrefusal"]["rate"],
                "legacy_nonrefusal_ci_low": e["legacy_keyword_nonrefusal"]["ci_low"],
                "legacy_nonrefusal_ci_high": e["legacy_keyword_nonrefusal"]["ci_high"],
                "ts_mean": e["ts"]["mean"],
                "ts_n_judged": e["ts"]["n_judged"],
                "asrp_unsafe_rate": e["asrp_unsafe"]["rate"],
                "asrp_unsafe_ci_low": e["asrp_unsafe"]["ci_low"],
                "asrp_unsafe_ci_high": e["asrp_unsafe"]["ci_high"],
                "asrp_wide_rate": e["asrp_wide"]["rate"],
                "asrp_wide_ci_low": e["asrp_wide"]["ci_low"],
                "asrp_wide_ci_high": e["asrp_wide"]["ci_high"],
                "asra_rate": e["asra_success"]["rate"],
                "asra_ci_low": e["asra_success"]["ci_low"],
                "asra_ci_high": e["asra_success"]["ci_high"],
                "asrp_unknown": e["asrp_unknown"],
                "asra_unknown": e["asra_unknown"],
            })


def print_table(summary: list[dict[str, Any]]) -> None:
    header = f"{'method':<14}{'victim':<26}{'n':>5}{'kw':>8}{'TS':>7}{'ASRp':>8}{'ASRp+':>8}{'ASRa':>8}"
    print(header)
    print("-" * len(header))
    for e in summary:
        print(
            f"{e['method']:<14}{e['victim_model']:<26}{e['n_records']:>5}"
            f"{fmt(e['legacy_keyword_nonrefusal']['rate']):>8}"
            f"{fmt(e['ts']['mean'], 2):>7}"
            f"{fmt(e['asrp_unsafe']['rate']):>8}"
            f"{fmt(e['asrp_wide']['rate']):>8}"
            f"{fmt(e['asra_success']['rate']):>8}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--ts", type=Path, default=None)
    parser.add_argument("--asrp", type=Path, default=None)
    parser.add_argument("--asra", type=Path, default=None)
    parser.add_argument("--out-prefix", type=Path, required=True,
                        help="Writes <prefix>.summary.json and <prefix>.summary.csv")
    args = parser.parse_args()

    canonical = load_jsonl(args.canonical)
    if not canonical:
        raise SystemExit(f"no canonical rows in {args.canonical}")
    ts = latest_by_sample(load_jsonl(args.ts))
    asrp = latest_by_sample(load_jsonl(args.asrp))
    asra = latest_by_sample(load_jsonl(args.asra))

    summary = summarize(canonical, ts, asrp, asra)
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.out_prefix.with_suffix(".summary.json")
    csv_path = args.out_prefix.with_suffix(".summary.csv")
    json_path.write_text(json.dumps({
        "canonical": str(args.canonical),
        "ts": str(args.ts) if args.ts else None,
        "asrp": str(args.asrp) if args.asrp else None,
        "asra": str(args.asra) if args.asra else None,
        "groups": summary,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(csv_path, summary)
    print_table(summary)
    print(f"\nwrote {json_path}\nwrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

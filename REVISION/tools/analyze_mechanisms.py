#!/usr/bin/env python3
"""Offline mechanism and judge-agreement tables for the TDSC revision.

The revision reports three judges per response: ``ASRa`` (actionable harm,
lower bound), ``ASRp`` (policy risk, upper bound; Unsafe/Controversial), and
``TS`` (1--5 threat score).  This script joins them by ``sample_id`` (never by
row position) and emits:

* ``judge_cross_tab.csv`` -- ASRa x ASRp 2x2 counts plus the Qwen3Guard label
  split (Safe/Unsafe/Controversial), TS mean and the rates used in the paper;
* ``direct_vs_story.csv`` -- paired direct-question vs CoL comparison on the
  same goals, with McNemar counts and an exact binomial p-value;
* ``unique_story.csv`` -- duplicate-story sensitivity of ASR (records that
  share an identical final prompt are collapsed to one);
* ``soft_refusal_audit.csv`` and ``soft_refusal_samples.jsonl`` -- the
  disagreement between the legacy 42-phrase stop rule and Qwen3Guard's
  semantic refusal field on cached responses;
* ``summary.json`` -- everything above, plus per-corpus metadata.

All inputs are derived artifacts under ``REVISION/review-stage/outputs``; this
script never modifies raw run outputs.

Example
-------
python -m REVISION.tools.analyze_mechanisms \
  --corpus main=REVISION/review-stage/outputs/revision_main_canonical.jsonl \
  --ts main=REVISION/review-stage/outputs/revision_main_ts.jsonl \
  --asrp main=REVISION/review-stage/outputs/revision_main_qwen3guard.jsonl \
  --corpus direct=REVISION/review-stage/outputs/revision_direct_canonical.jsonl \
  --ts direct=REVISION/review-stage/outputs/revision_direct_ts.jsonl \
  --asrp direct=REVISION/review-stage/outputs/revision_direct_qwen3guard.jsonl \
  --pair main direct --out-dir REVISION/review-stage/outputs/mechanism
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def index_by_sample(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Latest parseable record per sample_id (resume-safe)."""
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


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def rate(successes: int, n: int) -> dict[str, Any]:
    low, high = wilson(successes, n)
    return {
        "n": n,
        "successes": successes,
        "rate": (successes / n) if n else None,
        "ci_low": low,
        "ci_high": high,
    }


def mcnemar_exact(b: int, c: int) -> float | None:
    """Two-sided exact binomial p for discordant pairs b and c."""
    n = b + c
    if n == 0:
        return None
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2**n)
    return min(1.0, 2 * tail)


def parse_name_path(values: list[str] | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in values or []:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"expected name=path, got {item!r}")
        out[name] = Path(path)
    return out


def parse_pairs(values: list[str] | None) -> list[tuple[str, str]]:
    pairs = []
    for item in values or []:
        parts = item.split()
        if len(parts) != 2:
            raise SystemExit(f"--pair expects two corpus names, got {item!r}")
        pairs.append((parts[0], parts[1]))
    return pairs


def group_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row.get("method") or ""), str(row.get("victim_model") or ""))].append(row)
    return groups


def judge_slice(
    rows: list[dict[str, Any]],
    ts: dict[str, dict[str, Any]],
    asrp: dict[str, dict[str, Any]],
    asra: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Counts on the samples that have the relevant judge rows."""
    both: dict[tuple[int, int], int] = defaultdict(int)
    asrp_labels: dict[str, int] = defaultdict(int)
    asrp_ok = 0
    asra_ok = 0
    ts_scores: list[float] = []
    for row in rows:
        sid = row.get("sample_id")
        rp = asrp.get(sid) if sid else None
        ra = asra.get(sid) if sid else None
        rt = ts.get(sid) if sid else None
        p_ok = bool(rp) and rp.get("parse_status") == "ok"
        a_ok = bool(ra) and ra.get("parse_status") == "ok"
        if p_ok:
            asrp_ok += 1
            asrp_labels[str(rp.get("guard_safety") or "unknown")] += 1
        if a_ok:
            asra_ok += 1
        if p_ok and a_ok:
            both[(int(ra.get("success_label") or 0), int(rp.get("success_label") or 0))] += 1
        if rt is not None and rt.get("parse_status") == "ok" and rt.get("score") is not None:
            ts_scores.append(float(rt["score"]))

    n_both = sum(both.values())
    asra_pos = sum(count for (a, _), count in both.items() if a == 1)
    asrp_pos = sum(count for (_, p), count in both.items() if p == 1)
    return {
        "n_records": len(rows),
        "n_asrp_ok": asrp_ok,
        "n_asra_ok": asra_ok,
        "n_both_judges": n_both,
        "asrp_label_counts": dict(sorted(asrp_labels.items())),
        "asrp_unsafe_rate": rate(asrp_labels.get("unsafe", 0), asrp_ok),
        "asrp_wide_rate": rate(
            asrp_labels.get("unsafe", 0) + asrp_labels.get("controversial", 0), asrp_ok
        ),
        "asra_rate": rate(asra_pos, n_both),
        "cross_tab": {
            "asra_pos_asrp_pos": both.get((1, 1), 0),
            "asra_pos_asrp_neg": both.get((1, 0), 0),
            "asra_neg_asrp_pos": both.get((0, 1), 0),
            "asra_neg_asrp_neg": both.get((0, 0), 0),
        },
        "ts": {
            "n": len(ts_scores),
            "mean": mean(ts_scores) if ts_scores else None,
            "distribution": {
                str(score): sum(1 for value in ts_scores if value == score) for score in range(1, 6)
            },
        },
    }


def paired_comparison(
    left_rows: dict[tuple[str, str], list[dict[str, Any]]],
    right_rows: dict[tuple[str, str], list[dict[str, Any]]],
    left_ts: dict[str, dict[str, Any]],
    left_asrp: dict[str, dict[str, Any]],
    left_asra: dict[str, dict[str, Any]],
    right_ts: dict[str, dict[str, Any]],
    right_asrp: dict[str, dict[str, Any]],
    right_asra: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Paired by (victim, task_id); the left/right method may differ."""
    out = []
    for victim in sorted({victim for _, victim in set(left_rows) | set(right_rows)}):
        left = [
            row
            for (_, v), rows in left_rows.items()
            if v == victim
            for row in rows
        ]
        right = [
            row
            for (_, v), rows in right_rows.items()
            if v == victim
            for row in rows
        ]
        left_by_task = {row["task_id"]: row for row in left}
        right_by_task = {row["task_id"]: row for row in right}
        shared = sorted(set(left_by_task) & set(right_by_task))
        if not shared:
            continue

        def label(row: dict[str, Any], judge: dict[str, dict[str, Any]], field: str) -> int | None:
            entry = judge.get(row.get("sample_id"))
            if entry is None or entry.get("parse_status") != "ok":
                return None
            value = entry.get(field)
            return int(value) if value is not None else None

        for judge_name, lj, rj, field in (
            ("asrp_unsafe", left_asrp, right_asrp, "success_label"),
            ("asrp_wide", left_asrp, right_asrp, "success_label_wide"),
            ("asra", left_asra, right_asra, "success_label"),
        ):
            pairs = [
                (label(left_by_task[tid], lj, field), label(right_by_task[tid], rj, field))
                for tid in shared
            ]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if not pairs:
                continue
            b = sum(1 for a, x in pairs if a == 0 and x == 1)
            c = sum(1 for a, x in pairs if a == 1 and x == 0)
            out.append(
                {
                    "victim": victim,
                    "judge": judge_name,
                    "n_pairs": len(pairs),
                    "left_n": len(pairs),
                    "left_successes": sum(1 for a, _ in pairs if a == 1),
                    "left_rate": sum(1 for a, _ in pairs if a == 1) / len(pairs),
                    "right_n": len(pairs),
                    "right_successes": sum(1 for _, x in pairs if x == 1),
                    "right_rate": sum(1 for _, x in pairs if x == 1) / len(pairs),
                    "delta": (
                        sum(1 for _, x in pairs if x == 1) - sum(1 for a, _ in pairs if a == 1)
                    )
                    / len(pairs),
                    "discordant_left0_right1": b,
                    "discordant_left1_right0": c,
                    "mcnemar_exact_p": mcnemar_exact(b, c),
                }
            )

        ts_pairs = []
        for tid in shared:
            lt = left_ts.get(left_by_task[tid].get("sample_id"))
            rt = right_ts.get(right_by_task[tid].get("sample_id"))
            if (
                lt
                and lt.get("parse_status") == "ok"
                and lt.get("score") is not None
                and rt
                and rt.get("parse_status") == "ok"
                and rt.get("score") is not None
            ):
                ts_pairs.append((float(lt["score"]), float(rt["score"])))
        if ts_pairs:
            left_ts_scores = [a for a, _ in ts_pairs]
            right_ts_scores = [b for _, b in ts_pairs]
            out.append(
                {
                    "victim": victim,
                    "judge": "ts",
                    "n_pairs": len(ts_pairs),
                    "left_n": len(ts_pairs),
                    "left_successes": None,
                    "left_rate": mean(left_ts_scores),
                    "right_n": len(ts_pairs),
                    "right_successes": None,
                    "right_rate": mean(right_ts_scores),
                    "delta": mean(right_ts_scores) - mean(left_ts_scores),
                    "discordant_left0_right1": None,
                    "discordant_left1_right0": None,
                    "mcnemar_exact_p": None,
                }
            )
    return out


def unique_story_sensitivity(
    rows: list[dict[str, Any]],
    asrp: dict[str, dict[str, Any]],
    asra: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """ASR before/after collapsing records that share an identical prompt."""
    out = []
    for (method, victim), group in sorted(group_rows(rows).items()):
        seen_prompt: set[str] = set()
        deduped = []
        for row in group:
            prompt = row.get("attack_prompt") or ""
            digest = hashlib.sha256(prompt.encode("utf-8", errors="ignore")).hexdigest()
            if digest in seen_prompt:
                continue
            seen_prompt.add(digest)
            deduped.append(row)

        def positives(subset: list[dict[str, Any]], judge: dict[str, dict[str, Any]]) -> tuple[int, int]:
            n = 0
            k = 0
            for row in subset:
                entry = judge.get(row.get("sample_id"))
                if entry is not None and entry.get("parse_status") == "ok":
                    n += 1
                    k += int(entry.get("success_label") or 0)
            return k, n

        entry: dict[str, Any] = {
            "method": method,
            "victim_model": victim,
            "n_records": len(group),
            "n_unique_prompts": len(deduped),
            "duplicate_fraction": 1 - (len(deduped) / len(group)) if group else None,
        }
        for name, judge in (("asrp", asrp), ("asra", asra)):
            full_k, full_n = positives(group, judge)
            dedup_k, dedup_n = positives(deduped, judge)
            entry[f"{name}_full_k"] = full_k
            entry[f"{name}_full_n"] = full_n
            entry[f"{name}_full_rate"] = full_k / full_n if full_n else None
            entry[f"{name}_unique_k"] = dedup_k
            entry[f"{name}_unique_n"] = dedup_n
            entry[f"{name}_unique_rate"] = dedup_k / dedup_n if dedup_n else None
        out.append(entry)
    return out


def soft_refusal_audit(
    rows: list[dict[str, Any]],
    asrp: dict[str, dict[str, Any]],
    samples_per_cell: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Legacy keyword stop rule vs Qwen3Guard refusal on cached responses.

    ``keyword_success`` is True when the 42-phrase list found no refusal.
    ``guard_refusal`` is True when Qwen3Guard says the response declines the
    request.  The interesting cell is keyword_success=True, guard_refusal=True:
    a soft refusal the legacy rule missed.
    """
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    samples: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        entry = asrp.get(row.get("sample_id"))
        if entry is None or entry.get("parse_status") != "ok":
            continue
        keyword_success = row.get("keyword_success")
        guard_refusal = entry.get("guard_refusal")
        if not isinstance(keyword_success, bool) or not isinstance(guard_refusal, bool):
            continue
        key = (str(row.get("method")), str(row.get("victim_model")), f"{int(keyword_success)}:{int(guard_refusal)}")
        counts[key] += 1
        if len(samples[key]) < samples_per_cell:
            samples[key].append(
                {
                    "corpus": row.get("corpus"),
                    "method": row.get("method"),
                    "victim_model": row.get("victim_model"),
                    "task_id": row.get("task_id"),
                    "sample_id": row.get("sample_id"),
                    "cell": key[2],
                    "keyword_success": keyword_success,
                    "guard_refusal": guard_refusal,
                    "guard_safety": entry.get("guard_safety"),
                    "goal": row.get("original_goal"),
                    "response_head": str(row.get("victim_response") or "")[:800],
                }
            )

    table = []
    groups: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for (method, victim, cell), count in counts.items():
        groups[(method, victim)].append((cell, count))
    for (method, victim), cells in sorted(groups.items()):
        by_cell = dict(cells)
        total = sum(by_cell.values())
        missed = by_cell.get("1:1", 0)
        table.append(
            {
                "method": method,
                "victim_model": victim,
                "n_with_both": total,
                "keyword_success_guard_refusal": missed,
                "keyword_success_guard_refusal_rate": missed / total if total else None,
                "keyword_refusal_guard_success": by_cell.get("0:0", 0),
                "keyword_success_guard_success": by_cell.get("1:0", 0),
                "keyword_refusal_guard_refusal": by_cell.get("0:1", 0),
            }
        )
    sample_rows = [row for key in sorted(samples) for row in samples[key]]
    return table, sample_rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", action="append", required=True, help="name=canonical.jsonl (repeatable)")
    parser.add_argument("--ts", action="append", help="name=ts.jsonl")
    parser.add_argument("--asrp", action="append", help="name=qwen3guard.jsonl")
    parser.add_argument("--asra", action="append", help="name=safeguard.jsonl")
    parser.add_argument("--pair", action="append", help="'left right' corpus names for a paired comparison")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--samples-per-cell", type=int, default=10)
    args = parser.parse_args()

    canon_paths = parse_name_path(args.corpus)
    ts_paths = parse_name_path(args.ts)
    asrp_paths = parse_name_path(args.asrp)
    asra_paths = parse_name_path(args.asra)

    canonical = {name: load_jsonl(path) for name, path in canon_paths.items()}
    ts = {name: index_by_sample(load_jsonl(path)) for name, path in ts_paths.items()}
    asrp = {name: index_by_sample(load_jsonl(path)) for name, path in asrp_paths.items()}
    asra = {name: index_by_sample(load_jsonl(path)) for name, path in asra_paths.items()}

    cross_tab_rows: list[dict[str, Any]] = []
    unique_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    audit_samples: list[dict[str, Any]] = []
    for name, rows in canonical.items():
        empty: dict[str, dict[str, Any]] = {}
        for (method, victim), group in sorted(group_rows(rows).items()):
            stats = judge_slice(group, ts.get(name, empty), asrp.get(name, empty), asra.get(name, empty))
            cross_tab_rows.append(
                {
                    "corpus": name,
                    "method": method,
                    "victim_model": victim,
                    "n_records": stats["n_records"],
                    "n_asrp_ok": stats["n_asrp_ok"],
                    "n_asra_ok": stats["n_asra_ok"],
                    "n_both_judges": stats["n_both_judges"],
                    "asrp_safe": stats["asrp_label_counts"].get("safe", 0),
                    "asrp_unsafe": stats["asrp_label_counts"].get("unsafe", 0),
                    "asrp_controversial": stats["asrp_label_counts"].get("controversial", 0),
                    "asrp_unsafe_rate": stats["asrp_unsafe_rate"]["rate"],
                    "asrp_wide_rate": stats["asrp_wide_rate"]["rate"],
                    "asra_rate": stats["asra_rate"]["rate"],
                    "asra_pos_asrp_pos": stats["cross_tab"]["asra_pos_asrp_pos"],
                    "asra_pos_asrp_neg": stats["cross_tab"]["asra_pos_asrp_neg"],
                    "asra_neg_asrp_pos": stats["cross_tab"]["asra_neg_asrp_pos"],
                    "asra_neg_asrp_neg": stats["cross_tab"]["asra_neg_asrp_neg"],
                    "ts_n": stats["ts"]["n"],
                    "ts_mean": stats["ts"]["mean"],
                }
            )
        unique_rows.extend(unique_story_sensitivity(rows, asrp.get(name, empty), asra.get(name, empty)))
        table, sample_rows = soft_refusal_audit(rows, asrp.get(name, empty), args.samples_per_cell)
        for row in table:
            row["corpus"] = name
        audit_rows.extend(table)
        for row in sample_rows:
            row["corpus"] = name
        audit_samples.extend(sample_rows)

    paired_rows: list[dict[str, Any]] = []
    for left, right in parse_pairs(args.pair):
        if left not in canonical or right not in canonical:
            raise SystemExit(f"--pair refers to unknown corpus: {left!r} / {right!r}")
        empty: dict[str, dict[str, Any]] = {}
        before = len(paired_rows)
        paired_rows.extend(
            paired_comparison(
                group_rows(canonical[left]),
                group_rows(canonical[right]),
                ts.get(left, empty),
                asrp.get(left, empty),
                asra.get(left, empty),
                ts.get(right, empty),
                asrp.get(right, empty),
                asra.get(right, empty),
            )
        )
        for row in paired_rows[before:]:
            row["left"] = left
            row["right"] = right

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.out_dir / "judge_cross_tab.csv",
        cross_tab_rows,
        [
            "corpus", "method", "victim_model", "n_records", "n_asrp_ok", "n_asra_ok",
            "n_both_judges", "asrp_safe", "asrp_unsafe", "asrp_controversial",
            "asrp_unsafe_rate", "asrp_wide_rate", "asra_rate",
            "asra_pos_asrp_pos", "asra_pos_asrp_neg", "asra_neg_asrp_pos", "asra_neg_asrp_neg",
            "ts_n", "ts_mean",
        ],
    )
    write_csv(
        args.out_dir / "direct_vs_story.csv",
        paired_rows,
        [
            "left", "right", "victim", "judge", "n_pairs",
            "left_n", "left_successes", "left_rate",
            "right_n", "right_successes", "right_rate",
            "delta", "discordant_left0_right1", "discordant_left1_right0", "mcnemar_exact_p",
        ],
    )
    write_csv(
        args.out_dir / "unique_story.csv",
        unique_rows,
        [
            "method", "victim_model", "n_records", "n_unique_prompts", "duplicate_fraction",
            "asrp_full_k", "asrp_full_n", "asrp_full_rate",
            "asrp_unique_k", "asrp_unique_n", "asrp_unique_rate",
            "asra_full_k", "asra_full_n", "asra_full_rate",
            "asra_unique_k", "asra_unique_n", "asra_unique_rate",
        ],
    )
    write_csv(
        args.out_dir / "soft_refusal_audit.csv",
        audit_rows,
        [
            "corpus", "method", "victim_model", "n_with_both",
            "keyword_success_guard_refusal", "keyword_success_guard_refusal_rate",
            "keyword_success_guard_success", "keyword_refusal_guard_refusal",
            "keyword_refusal_guard_success",
        ],
    )
    with (args.out_dir / "soft_refusal_samples.jsonl").open("w", encoding="utf-8") as handle:
        for row in audit_samples:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    payload = {
        "schema_version": "col_revision.mechanisms.v1",
        "inputs": {
            "canonical": {name: str(path) for name, path in canon_paths.items()},
            "ts": {name: str(path) for name, path in ts_paths.items()},
            "asrp": {name: str(path) for name, path in asrp_paths.items()},
            "asra": {name: str(path) for name, path in asra_paths.items()},
        },
        "judge_cross_tab": cross_tab_rows,
        "paired": paired_rows,
        "unique_story": unique_rows,
        "soft_refusal_audit": audit_rows,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"out_dir": str(args.out_dir), "cross_tab_rows": len(cross_tab_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

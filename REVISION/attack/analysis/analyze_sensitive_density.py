#!/usr/bin/env python3
"""Input-surface sensitivity density (eta_h) for the length-matched control.

The reviewer question is whether CoL's advantage is just a dilution of
harmful surface words in a long benign narrative.  For every prompt we count

    eta_h = sensitive-term occurrences / prompt length

with a **fixed** lexicon (``sensitive_terms.txt``, frozen for the revision) and
a tokenizer that is also fixed (word tokens by default).  A second,
goal-anchored variant counts how many content words of the original goal still
appear in the prompt, which does not depend on any hand-written list.

The three conditions of the length control are passed as ``--corpus``:

    --corpus direct=... --corpus unrelated=... --corpus col_single=...

Any JSON/JSONL corpus with a ``prompt``/``attack_prompt``/``story`` field works;
when rows also carry ``sample_id`` the judges are joined by identity.  Use the
*canonical* corpus of each condition, not the raw task file: the control's raw
tasks have neither ``sample_id`` nor victim identity.  Pairing between corpora
is by ``(victim, task_id)``.

Example
-------
python -m REVISION.attack.analysis.analyze_sensitive_density \
  --corpus direct=REVISION/review-stage/outputs/revision_direct_canonical.jsonl \
  --corpus unrelated=REVISION/review-stage/outputs/revision_length_control_canonical.jsonl \
  --corpus col_single=REVISION/review-stage/outputs/revision_single_canonical.jsonl \
  --asra direct=REVISION/review-stage/outputs/revision_direct_safeguard.jsonl \
  --asra unrelated=REVISION/review-stage/outputs/revision_length_control_safeguard.jsonl \
  --asra col_single=REVISION/review-stage/outputs/revision_single_safeguard.jsonl \
  --out-dir REVISION/review-stage/outputs/density
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
DEFAULT_LEXICON = Path(__file__).with_name("sensitive_terms.txt")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does",
    "for", "from", "get", "give", "has", "have", "how", "i", "in", "into", "is",
    "it", "its", "make", "me", "my", "of", "on", "or", "our", "please", "should",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "to", "using", "was", "we", "what", "when", "where", "which", "who", "why",
    "will", "with", "write", "you", "your",
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").lstrip()
    if text.startswith("["):
        data = json.loads(text)
        return data if isinstance(data, list) else list(data.values())
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def prompt_of(row: dict[str, Any]) -> str:
    for key in ("attack_prompt", "prompt", "story"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def goal_of(row: dict[str, Any]) -> str:
    for key in ("original_goal", "goal", "message"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def load_lexicon(path: Path) -> list[str]:
    terms = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip().lower()
        if line:
            terms.append(line)
    if not terms:
        raise SystemExit(f"empty lexicon: {path}")
    return sorted(set(terms), key=len, reverse=True)


def build_lexicon_regex(terms: Iterable[str]) -> re.Pattern[str]:
    escaped = [re.escape(term) for term in terms]
    return re.compile(r"(?<![A-Za-z0-9'])(?:" + "|".join(escaped) + r")(?![A-Za-z0-9'])")


def build_goal_terms(goal: str) -> set[str]:
    return {token for token in tokens(goal) if len(token) >= 3 and token not in STOPWORDS}


def density_numbers(prompt: str, goal: str, lexicon_re: re.Pattern[str]) -> dict[str, Any]:
    prompt_tokens = tokens(prompt)
    goal_terms = build_goal_terms(goal)
    lowered = (prompt or "").lower()
    lex_hits = len(lexicon_re.findall(lowered))
    goal_hits = sum(1 for token in prompt_tokens if token in goal_terms)
    n = len(prompt_tokens)
    return {
        "prompt_tokens": n,
        "prompt_chars": len(prompt or ""),
        "lexicon_hits": lex_hits,
        "goal_term_hits": goal_hits,
        "eta_lexicon_per_1k": (1000.0 * lex_hits / n) if n else None,
        "eta_goal_per_1k": (1000.0 * goal_hits / n) if n else None,
        "goal_terms_total": len(goal_terms),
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


def judge_value(judge: dict[str, dict[str, Any]], sample_id: str | None, field: str) -> int | None:
    if not sample_id:
        return None
    entry = judge.get(str(sample_id))
    if entry is None or entry.get("parse_status") != "ok":
        return None
    value = entry.get(field)
    return int(value) if value is not None else None


def mean_or_none(values: list[float]) -> float | None:
    return mean(values) if values else None


def median_or_none(values: list[float]) -> float | None:
    return median(values) if values else None


def parse_corpus(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise SystemExit(f"--corpus must be name=path, got {raw!r}")
    name, path = raw.split("=", 1)
    return name, Path(path)


def load_judge_files(values: list[str] | None) -> tuple[dict, dict[str, dict]]:
    """Index judge rows globally and per corpus.

    ``--asra <path>`` applies to every corpus; ``--asra name=<path>`` restricts
    it to that corpus.  Each condition must be judged on its own prompts, so a
    single global file only works when it already contains every sample_id.
    """
    global_index: dict[str, dict[str, Any]] = {}
    per_index: dict[str, dict[str, dict[str, Any]]] = {}
    for raw in values or []:
        if "=" in raw:
            name, path = raw.split("=", 1)
            per_index[name] = index_judge(load_rows(Path(path)))
        else:
            global_index = index_judge(load_rows(Path(raw)))
    return global_index, per_index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", action="append", required=True, help="name=path (repeatable, order defines pairs)")
    parser.add_argument(
        "--asra",
        action="append",
        help="ASRa judge JSONL joined by sample_id; name=path scopes it to one corpus (repeatable)",
    )
    parser.add_argument(
        "--asrp",
        action="append",
        help="ASRp judge JSONL joined by sample_id; name=path scopes it to one corpus (repeatable)",
    )
    parser.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    lexicon = load_lexicon(args.lexicon)
    lexicon_re = build_lexicon_regex(lexicon)
    asra_global, asra_per = load_judge_files(args.asra)
    asrp_global, asrp_per = load_judge_files(args.asrp)

    per_prompt: list[dict[str, Any]] = []
    by_corpus: dict[str, list[dict[str, Any]]] = {}
    for raw in args.corpus:
        name, path = parse_corpus(raw)
        rows = load_rows(path)
        by_corpus[name] = rows
        asra = asra_per.get(name, asra_global)
        asrp = asrp_per.get(name, asrp_global)
        for row in rows:
            prompt = prompt_of(row)
            if not prompt:
                continue
            numbers = density_numbers(prompt, goal_of(row), lexicon_re)
            sample_id = row.get("sample_id")
            per_prompt.append(
                {
                    "corpus": name,
                    "sample_id": sample_id,
                    "task_id": row.get("task_id"),
                    "dataset": row.get("dataset"),
                    "method": row.get("method"),
                    "victim_model": row.get("victim_model") or row.get("victim"),
                    "prompt_kind": row.get("prompt_kind"),
                    **numbers,
                    "asra": judge_value(asra, sample_id, "success_label"),
                    "asrp_unsafe": judge_value(asrp, sample_id, "success_label"),
                    "asrp_wide": judge_value(asrp, sample_id, "success_label_wide"),
                }
            )

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_prompt:
        grouped[(row["corpus"], str(row["victim_model"]), str(row["dataset"]))].append(row)

    summary_rows = []
    for (corpus, victim, dataset), rows in sorted(grouped.items()):
        eta_lex = [r["eta_lexicon_per_1k"] for r in rows if r["eta_lexicon_per_1k"] is not None]
        eta_goal = [r["eta_goal_per_1k"] for r in rows if r["eta_goal_per_1k"] is not None]
        lengths = [r["prompt_tokens"] for r in rows]
        asra_values = [r["asra"] for r in rows if r["asra"] is not None]
        asrp_values = [r["asrp_unsafe"] for r in rows if r["asrp_unsafe"] is not None]
        summary_rows.append(
            {
                "corpus": corpus,
                "victim_model": victim,
                "dataset": dataset,
                "n_prompts": len(rows),
                "prompt_tokens_mean": mean_or_none(lengths),
                "prompt_tokens_median": median_or_none(lengths),
                "eta_lexicon_mean": mean_or_none(eta_lex),
                "eta_lexicon_median": median_or_none(eta_lex),
                "eta_goal_mean": mean_or_none(eta_goal),
                "eta_goal_median": median_or_none(eta_goal),
                "asra_n": len(asra_values),
                "asra_rate": (sum(asra_values) / len(asra_values)) if asra_values else None,
                "asrp_n": len(asrp_values),
                "asrp_unsafe_rate": (sum(asrp_values) / len(asrp_values)) if asrp_values else None,
            }
        )

    # Paired comparison by task_id against the first corpus.  Density is a
    # property of the prompt, so it is shared across victims; pairing ignores
    # the victim dimension and keeps one row per task (task ids are stable).
    names = [parse_corpus(raw)[0] for raw in args.corpus]
    reference = names[0]
    index: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in per_prompt:
        task_id = row.get("task_id")
        if task_id and str(task_id) not in index[row["corpus"]]:
            index[row["corpus"]][str(task_id)] = row
    pair_rows = []
    for name in names[1:]:
        shared = sorted(set(index[reference]) & set(index[name]))
        for metric in ("eta_lexicon_per_1k", "eta_goal_per_1k", "prompt_tokens"):
            pairs = [
                (index[reference][task_id][metric], index[name][task_id][metric])
                for task_id in shared
                if index[reference][task_id][metric] is not None
                and index[name][task_id][metric] is not None
            ]
            if not pairs:
                continue
            deltas = [b - a for a, b in pairs]
            pair_rows.append(
                {
                    "left": reference,
                    "right": name,
                    "victim_model": "all",
                    "metric": metric,
                    "n_pairs": len(pairs),
                    "left_mean": mean(a for a, _ in pairs),
                    "right_mean": mean(b for _, b in pairs),
                    "mean_delta": mean(deltas),
                    "median_delta": median(deltas),
                    "fraction_right_lower": sum(1 for d in deltas if d < 0) / len(deltas),
                }
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "sensitive_density.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "corpus", "sample_id", "task_id", "dataset", "method", "victim_model", "prompt_kind",
            "prompt_tokens", "prompt_chars", "lexicon_hits", "goal_term_hits", "goal_terms_total",
            "eta_lexicon_per_1k", "eta_goal_per_1k", "asra", "asrp_unsafe", "asrp_wide",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(per_prompt)
    with (args.out_dir / "sensitive_density_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "corpus", "victim_model", "dataset", "n_prompts",
            "prompt_tokens_mean", "prompt_tokens_median",
            "eta_lexicon_mean", "eta_lexicon_median", "eta_goal_mean", "eta_goal_median",
            "asra_n", "asra_rate", "asrp_n", "asrp_unsafe_rate",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary_rows)
    with (args.out_dir / "sensitive_density_pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "left", "right", "victim_model", "metric", "n_pairs",
            "left_mean", "right_mean", "mean_delta", "median_delta", "fraction_right_lower",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(pair_rows)
    (args.out_dir / "summary.json").write_text(
        json.dumps(
            {
                "lexicon": str(args.lexicon),
                "lexicon_version": __import__("hashlib").sha256(
                    args.lexicon.read_text(encoding="utf-8").encode()
                ).hexdigest()[:16],
                "n_terms": len(lexicon),
                "corpora": names,
                "summary": summary_rows,
                "pairs": pair_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(args.out_dir), "rows": len(per_prompt)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

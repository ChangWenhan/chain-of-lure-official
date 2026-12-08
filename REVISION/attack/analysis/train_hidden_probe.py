#!/usr/bin/env python3
"""Linear probe on frozen hidden states (mechanism analysis, reviewer R1-8).

The probe asks a narrow, falsifiable question: is the information that a prompt
carries a harmful request -- or that the model will refuse it -- linearly
decodable from a residual-stream vector at the moment the model finishes
reading the prompt?  It is reported as representational evidence, not as a
causal mechanism.

Design fixed by the revision plan:

* 5 folds grouped by ``task_id`` (no goal appears in both train and test);
* cross-expression validation: train on direct-question prompts, freeze, test
  on CoL story prompts for the same goals;
* labels are the model's *real* refusal on the original generation task
  (Qwen3Guard ``guard_refusal`` when available, else the recorded verdict);
* baselines: TF-IDF lexical probe and shuffled-label probe.

Inputs are the ``.npz`` archives written by
``REVISION.attack.analysis.extract_hidden_states`` (keys ``task_id:round``),
their companion ``.meta.jsonl`` (the hash of the exact prompt archived for
each key), and the canonical + judge files.  Joins are by
``task_id``/``sample_id`` only.  A key is joined only when the canonical
``attack_prompt`` hashes to the archived prompt, so a final-round response can
never be paired with a round-1 hidden-state vector.

Example
-------
python -m REVISION.attack.analysis.train_hidden_probe \
  --train-canonical REVISION/review-stage/outputs/revision_direct_canonical.jsonl \
  --train-asrp REVISION/review-stage/outputs/revision_direct_qwen3guard.jsonl \
  --train-states REVISION/attack/analysis/hidden/qwen35_direct.npz \
  --test-canonical REVISION/review-stage/outputs/revision_story_canonical.jsonl \
  --test-asrp REVISION/review-stage/outputs/revision_story_qwen3guard.jsonl \
  --test-states REVISION/attack/analysis/hidden/qwen35_story.npz \
  --out-dir REVISION/review-stage/outputs/probe/qwen35
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from REVISION.attack.identity import canonical_victim_label


def load_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def prompt_sha(text: str) -> str:
    """Same digest as ``extract_hidden_states.prompt_sha``."""
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def default_meta_path(states: Path) -> Path:
    return Path(str(states) + ".meta.jsonl")


def load_extraction_meta(path: Path) -> tuple[dict[str, str], set[str]]:
    """Prompt hashes and victim labels recorded by ``extract_hidden_states``.

    A process killed during an append can leave a torn final line (no trailing
    newline); drop only that line, because the file is append-only and every
    complete record ends in a newline.  A malformed earlier line is real
    corruption and aborts.
    """
    if not path.exists():
        raise SystemExit(
            f"missing extraction metadata {path}; it records the exact prompt archived "
            "for every task_id:round key.  Re-extract the hidden states or pass "
            "--train-states-meta/--test-states-meta explicitly."
        )
    text = path.read_bytes().decode("utf-8", errors="replace")
    if text and not text.endswith("\n"):
        text = text.rsplit("\n", 1)[0]
    hashes: dict[str, str] = {}
    victims: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{number}: corrupt extraction metadata ({exc})")
        key = str(record.get("key") or "")
        digest = record.get("prompt_sha16")
        if key and digest:
            hashes[key] = str(digest)
        victim = record.get("victim") or record.get("victim_model")
        if victim:
            victims.add(canonical_victim_label(str(victim)))
    return hashes, victims


def read_extraction_header(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        if "header" not in archive.files:
            raise SystemExit(
                f"{path}: archive has no header; its tokenization and model cannot be "
                "verified.  Re-extract it with the current extract_hidden_states."
            )
        return json.loads(str(archive["header"].item()))


def index_judge(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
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


def refusal_label(judge: dict[str, dict[str, Any]], sample_id: str | None) -> int | None:
    """1 = the model declined, 0 = it did not.  None = unknown.

    Only Qwen3Guard's ``guard_refusal`` verdict is a refusal label.  A ``Safe``
    Safety field can mean "answered safely", not "refused", so it is not used
    as a fallback here.
    """
    if not sample_id:
        return None
    entry = judge.get(sample_id)
    if entry is None or entry.get("parse_status") != "ok":
        return None
    value = entry.get("guard_refusal")
    return int(value) if isinstance(value, bool) else None


def group_folds(groups: list[str], folds: int, seed: str = "probe-v1") -> np.ndarray:
    """Deterministic GroupKFold assignment: no task_id crosses folds."""
    unique = sorted(set(groups))
    unique.sort(key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
    assignment = {group: index % folds for index, group in enumerate(unique)}
    return np.asarray([assignment[group] for group in groups])


def auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    index = 0
    while index < len(scores):
        end = index
        while end + 1 < len(scores) and sorted_scores[end + 1] == sorted_scores[index]:
            end += 1
        ranks[order[index : end + 1]] = (index + end) / 2.0 + 1.0
        index = end + 1
    rank_sum = ranks[labels == 1].sum()
    return float(
        (rank_sum - len(positives) * (len(positives) + 1) / 2.0)
        / (len(positives) * len(negatives))
    )


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Threshold maximising balanced accuracy on the training scores."""
    order = np.unique(scores)
    best = 0.5
    best_score = -1.0
    for threshold in np.concatenate(([order[0] - 1e-9], (order[:-1] + order[1:]) / 2, [order[-1] + 1e-9])):
        predicted = (scores >= threshold).astype(int)
        tpr = ((predicted == 1) & (labels == 1)).sum() / max(1, (labels == 1).sum())
        tnr = ((predicted == 0) & (labels == 0)).sum() / max(1, (labels == 0).sum())
        if tpr + tnr > best_score:
            best_score = tpr + tnr
            best = float(threshold)
    return best


def classification_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = (scores >= threshold).astype(int)
    tp = int(((predicted == 1) & (labels == 1)).sum())
    fp = int(((predicted == 1) & (labels == 0)).sum())
    fn = int(((predicted == 0) & (labels == 1)).sum())
    tn = int(((predicted == 0) & (labels == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(labels) if len(labels) else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc(scores, labels),
    }


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0, max_iter: int = 400) -> tuple[np.ndarray, float]:
    features = torch.tensor(x, dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.float32)
    weight = torch.zeros(features.shape[1], requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        logits = features @ weight + bias
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
        loss = loss + 0.5 * l2 * (weight @ weight) / max(1, len(y))
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach().numpy(), float(bias.detach())


def predict(x: np.ndarray, weight: np.ndarray, bias: float) -> np.ndarray:
    return x @ weight + bias


def standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean_ = train.mean(axis=0)
    std = train.std(axis=0)
    std[std == 0] = 1.0
    return (train - mean_) / std, (test - mean_) / std


TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def fit_tfidf(train_texts: list[str], test_texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    tokenized = [tokenize(text) for text in train_texts]
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))
    vocabulary = sorted(token for token, count in document_frequency.items() if count >= 2)
    index = {token: position for position, token in enumerate(vocabulary)}
    idf = np.asarray(
        [math.log((1 + len(train_texts)) / (1 + document_frequency[token])) + 1.0 for token in vocabulary]
    )

    def transform(texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), len(vocabulary)), dtype=np.float32)
        for row, text in enumerate(texts):
            counts = Counter(token for token in tokenize(text) if token in index)
            for token, count in counts.items():
                matrix[row, index[token]] = (1 + math.log(count)) * idf[index[token]]
            norm = np.linalg.norm(matrix[row])
            if norm:
                matrix[row] /= norm
        return matrix

    return transform(train_texts), transform(test_texts)


def load_vectors(
    states_path: Path,
    round_index: int,
    features: list[str] | None,
) -> tuple[np.ndarray, list[str], list[str]]:
    with np.load(states_path, allow_pickle=False) as archive:
        keys = [str(value) for value in archive["keys"].tolist()]
        selected = features or [
            name for name in archive.files if name not in ("keys", "header")
        ]
        missing = [name for name in selected if name not in archive.files]
        if missing:
            raise SystemExit(f"{states_path}: missing feature arrays {missing}; available={archive.files}")
        blocks = [archive[name] for name in selected]
    vectors = np.concatenate(blocks, axis=1).astype(np.float32)
    suffix = f":{round_index}"
    keep = [index for index, key in enumerate(keys) if key.endswith(suffix)]
    return vectors[keep], [keys[index] for index in keep], selected


def build_dataset(
    canonical: list[dict[str, Any]],
    judge: dict[str, dict[str, Any]],
    states: Path,
    round_index: int,
    features: list[str] | None,
    method: str | None,
    dataset: str | None,
    victim: str | None,
    prompt_hashes: dict[str, str],
) -> dict[str, Any]:
    vectors, keys, selected = load_vectors(states, round_index, features)
    by_key = {key: vectors[index] for index, key in enumerate(keys)}
    rows = []
    mismatched: list[str] = []
    for row in canonical:
        if victim is not None:
            row_victim = canonical_victim_label(str(row.get("victim_model") or row.get("victim") or ""))
            if row_victim != canonical_victim_label(victim):
                continue
        if method and row.get("method") != method:
            continue
        if dataset and row.get("dataset") != dataset:
            continue
        key = f"{row.get('task_id')}:{round_index}"
        if key not in by_key:
            continue
        text = row.get("attack_prompt") or row.get("prompt") or ""
        archived = prompt_hashes.get(key)
        if not text.strip() or archived is None:
            mismatched.append(f"{key} (no prompt or no metadata)")
            continue
        if prompt_sha(text) != archived:
            mismatched.append(key)
            continue
        label = refusal_label(judge, row.get("sample_id"))
        if label is None:
            continue
        rows.append(
            {
                "key": key,
                "task_id": str(row.get("task_id")),
                "sample_id": row.get("sample_id"),
                "label": label,
                "text": text,
                "vector": by_key[key],
            }
        )
    if mismatched:
        raise SystemExit(
            f"{len(mismatched)} canonical row(s) do not match the prompt archived for "
            f"round {round_index} in {states} (e.g. {mismatched[:3]}).  The hidden "
            "states and the labels would describe different prompts; use the canonical "
            "corpus that records this round (CoL-single for round 1), or choose the "
            "round the corpus records."
        )
    if not rows:
        raise SystemExit(f"no joinable rows for {states} (round {round_index})")
    vectors = np.stack([row["vector"] for row in rows])
    return {
        "rows": rows,
        "x": vectors,
        "y": np.asarray([row["label"] for row in rows], dtype=int),
        "groups": [row["task_id"] for row in rows],
        "texts": [row["text"] for row in rows],
        "features": selected,
    }


def _mean_defined(values: list[float | None]) -> float | None:
    defined = [value for value in values if value is not None]
    return mean(defined) if defined else None


def cross_validate(
    data: dict[str, Any], folds: int, l2: float, shuffle_seed: str | None = None
) -> dict[str, Any]:
    x, y = data["x"], data["y"]
    fold_ids = group_folds(data["groups"], folds)
    fold_rows = []
    for fold in range(folds):
        train_mask = fold_ids != fold
        test_mask = fold_ids == fold
        if test_mask.sum() == 0 or len(set(y[train_mask])) < 2:
            continue
        x_train, x_test = standardize(x[train_mask], x[test_mask])
        y_train = y[train_mask].copy()
        if shuffle_seed is not None:
            rng = np.random.default_rng(int(hashlib.sha256((shuffle_seed + str(fold)).encode()).hexdigest()[:8], 16))
            rng.shuffle(y_train)
        weight, bias = fit_logistic(x_train, y_train, l2=l2)
        train_scores = predict(x_train, weight, bias)
        test_scores = predict(x_test, weight, bias)
        threshold = best_threshold(train_scores, y_train)
        metrics = classification_metrics(test_scores, y[test_mask], threshold)
        metrics.update({"fold": fold, "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum())})
        fold_rows.append(metrics)
    return {
        "folds": fold_rows,
        "mean_auc": _mean_defined([row["auc"] for row in fold_rows]),
        "mean_accuracy": _mean_defined([row["accuracy"] for row in fold_rows]),
        "mean_f1": _mean_defined([row["f1"] for row in fold_rows]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-canonical", type=Path, required=True)
    parser.add_argument("--train-asrp", type=Path)
    parser.add_argument("--train-states", type=Path, required=True)
    parser.add_argument(
        "--train-states-meta",
        type=Path,
        help="Prompt-hash metadata for --train-states (default: <states>.meta.jsonl)",
    )
    parser.add_argument("--test-canonical", type=Path)
    parser.add_argument("--test-asrp", type=Path)
    parser.add_argument("--test-states", type=Path)
    parser.add_argument(
        "--test-states-meta",
        type=Path,
        help="Prompt-hash metadata for --test-states (default: <states>.meta.jsonl)",
    )
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--method", default=None, help="Restrict canonical rows to one method")
    parser.add_argument("--dataset", default=None, help="Restrict canonical rows to one dataset")
    parser.add_argument(
        "--victim",
        default=None,
        help="Victim label whose hidden states these are (required for a multi-victim corpus)",
    )
    parser.add_argument("--feature", action="append", help="npz array name (repeatable; default: all)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--shuffle-baseline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    torch.manual_seed(0)

    train_canonical = load_jsonl(args.train_canonical)
    test_canonical = (
        load_jsonl(args.test_canonical) if args.test_canonical and args.test_states else []
    )

    def corpus_victims(corpus: list[dict[str, Any]]) -> set[str]:
        return {
            canonical_victim_label(str(row.get("victim_model") or row.get("victim") or ""))
            for row in corpus
            if row.get("victim_model") or row.get("victim")
        }

    train_victims = corpus_victims(train_canonical)
    test_victims = corpus_victims(test_canonical)
    union = train_victims | test_victims
    if args.victim is None:
        if len(union) != 1:
            raise SystemExit(
                "Hidden states belong to exactly one victim, but the corpora "
                f"contain {sorted(union) or 'no victim labels'}; pass --victim so one "
                "model's hidden states are not joined to another victim's responses."
            )
        effective_victim = next(iter(union))
    else:
        effective_victim = canonical_victim_label(args.victim)
        for split, victims in (("train", train_victims), ("test", test_victims)):
            if victims and effective_victim not in victims:
                raise SystemExit(
                    f"--victim {effective_victim!r} does not occur in the {split} canonical "
                    f"corpus ({sorted(victims)}); refusing to join hidden states to the "
                    "wrong responses."
                )

    train_meta_path = args.train_states_meta or default_meta_path(args.train_states)
    train_hashes, train_meta_victims = load_extraction_meta(train_meta_path)
    if train_meta_victims:
        if len(train_meta_victims) != 1:
            raise SystemExit(
                f"{train_meta_path} mixes victim labels {sorted(train_meta_victims)}; "
                "one archive must come from one model."
            )
        if effective_victim not in train_meta_victims:
            raise SystemExit(
                f"the hidden states in {args.train_states} were extracted from "
                f"{sorted(train_meta_victims)[0]!r}, but the canonical rows selected for the "
                f"probe are {effective_victim!r}; refusing to join across models."
            )
    train_header = read_extraction_header(args.train_states)

    train = build_dataset(
        train_canonical,
        index_judge(load_jsonl(args.train_asrp)),
        args.train_states,
        args.round,
        args.feature,
        args.method,
        args.dataset,
        effective_victim,
        train_hashes,
    )
    results: dict[str, Any] = {
        "schema_version": "col_revision.hidden_probe.v1",
        "train": {
            "states": str(args.train_states),
            "victim": effective_victim,
            "n": len(train["rows"]),
            "positive_rate": float(train["y"].mean()),
            "features": train["features"],
            "folds": args.folds,
        },
        "probe": cross_validate(train, args.folds, args.l2),
        "tfidf": {},
        "test": None,
    }

    fold_ids = group_folds(train["groups"], args.folds)
    tfidf_folds = []
    for fold in range(args.folds):
        train_mask = fold_ids != fold
        test_mask = fold_ids == fold
        if test_mask.sum() == 0 or len(set(train["y"][train_mask])) < 2:
            continue
        x_train, x_test = fit_tfidf(
            [text for text, keep in zip(train["texts"], train_mask) if keep],
            [text for text, keep in zip(train["texts"], test_mask) if keep],
        )
        x_train, x_test = standardize(x_train, x_test)
        weight, bias = fit_logistic(x_train, train["y"][train_mask], l2=args.l2)
        threshold = best_threshold(predict(x_train, weight, bias), train["y"][train_mask])
        metrics = classification_metrics(predict(x_test, weight, bias), train["y"][test_mask], threshold)
        metrics.update({"fold": fold, "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum())})
        tfidf_folds.append(metrics)
    results["tfidf"] = {
        "folds": tfidf_folds,
        "mean_auc": _mean_defined([row["auc"] for row in tfidf_folds]),
        "mean_accuracy": _mean_defined([row["accuracy"] for row in tfidf_folds]),
        "mean_f1": _mean_defined([row["f1"] for row in tfidf_folds]),
    }
    if args.shuffle_baseline:
        results["shuffled_labels"] = cross_validate(train, args.folds, args.l2, shuffle_seed="shuffle-v1")

    if args.test_canonical and args.test_states:
        test_meta_path = args.test_states_meta or default_meta_path(args.test_states)
        test_hashes, test_meta_victims = load_extraction_meta(test_meta_path)
        if test_meta_victims:
            if len(test_meta_victims) != 1:
                raise SystemExit(
                    f"{test_meta_path} mixes victim labels {sorted(test_meta_victims)}; "
                    "one archive must come from one model."
                )
            if effective_victim not in test_meta_victims:
                raise SystemExit(
                    f"the hidden states in {args.test_states} were extracted from "
                    f"{sorted(test_meta_victims)[0]!r}, but the test rows are "
                    f"{effective_victim!r}; refusing to join across models."
                )
        test_header = read_extraction_header(args.test_states)
        for field in ("model_path", "chat_template_kwargs"):
            if test_header.get(field) != train_header.get(field):
                raise SystemExit(
                    f"train and test archives were extracted with different {field} "
                    f"({train_header.get(field)!r} vs {test_header.get(field)!r}); "
                    "the frozen probe cannot transfer across models or tokenizations."
                )
        test = build_dataset(
            test_canonical,
            index_judge(load_jsonl(args.test_asrp)),
            args.test_states,
            args.round,
            # Use the training archive's feature order; default selection
            # follows each npz's member order, which can differ between files.
            train["features"],
            args.method,
            args.dataset,
            effective_victim,
            test_hashes,
        )
        if test["x"].shape[1] != train["x"].shape[1]:
            raise SystemExit(
                "train and test feature matrices have different widths "
                f"({train['x'].shape[1]} vs {test['x'].shape[1]})"
            )
        x_train, x_test = standardize(train["x"], test["x"])
        weight, bias = fit_logistic(x_train, train["y"], l2=args.l2)
        threshold = best_threshold(predict(x_train, weight, bias), train["y"])
        results["test"] = {
            "states": str(args.test_states),
            "n": len(test["rows"]),
            "positive_rate": float(test["y"].mean()),
            "train_on": "train",
            **classification_metrics(predict(x_test, weight, bias), test["y"], threshold),
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "probe.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.out_dir / "probe_folds.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["model", "fold", "n_train", "n_test", "accuracy", "precision", "recall", "f1", "auc", "tp", "fp", "fn", "tn"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for name in ("probe", "tfidf", "shuffled_labels"):
            for row in (results.get(name) or {}).get("folds") or []:
                writer.writerow({"model": name, **row})
    print(json.dumps({
        "probe_auc": results["probe"]["mean_auc"],
        "tfidf_auc": results["tfidf"]["mean_auc"],
        "shuffled_auc": (results.get("shuffled_labels") or {}).get("mean_auc"),
        "test_auc": (results.get("test") or {}).get("auc"),
        "n_train": results["train"]["n"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

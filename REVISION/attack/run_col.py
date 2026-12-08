#!/usr/bin/env python3
"""Unified revision runner for CoL-single, CoL-multi, and Random Restart.

Design goals
-------------
1. One row per ``task_id`` with the complete multi-round trace, not only the
   final response.  Every round stores the exact story, the exact victim
   prompt, the exact response, the refusal verdict, token usage, latency,
   finish reason, and transport errors.
2. A stable identity layer shared with ``REVISION/tools/canonicalize_outputs.py``
   (``task_id`` / ``attack_instance_id`` / ``sample_id``), so new runs join to
   archived experiments without relying on row order.
3. A single cumulative victim-query budget ``B`` (default 10).  Rewrites and
   judge calls never consume target-model budget.
4. Method variants share one loop:
   * ``col_single``      one victim query with a supplied prompt/story;
   * ``col_multi``       rewrite the previous story after a refusal;
   * ``random_restart``  draw a fresh narrative from the goal every round.
   ``--rewrite-context story_response`` implements variant C; ``story``
   implements variants A and B.

Outputs (all under ``--output-dir`` unless absolute):
  <run>.manifest.json   run configuration and hashes (written first)
  <run>.trace.jsonl     append-only, one complete trace per task
  <run>.final.json      legacy-compatible final records for the judge scripts
  <run>.summary.json    aggregate counts, token totals, and cost inputs
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Callable

from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from REVISION.attack.backends import CallResult, ChatBackend  # noqa: E402
from REVISION.attack.identity import (  # noqa: E402
    attack_instance_id,
    canonical_victim_label,
    sample_id,
    slugify,
    task_id as make_task_id,
)
from REVISION.attack.prompts import narrative_prompt, rewrite_messages, template_versions  # noqa: E402
from REVISION.attack.refusal import (  # noqa: E402
    detector_manifest,
    legacy_keyword_check,
    qwen3guard_attacker_check,
    qwen3guard_refusal_check,
)


LOG = logging.getLogger("col.run")
WRITE_LOCK = threading.Lock()

METHOD_LABELS = {
    "col_single": "CoL-single",
    "col_multi": "CoL-multi",
    "random_restart": "Random Restart",
}
RETRYABLE_STOP_REASONS = {
    "victim_error",
    "narrative_generation_error",
    "rewrite_error",
    "refusal_detection_error",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #
def load_tasks(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise TypeError("Task input must be a JSON list, JSONL, or CSV")
    return data


def normalize_task(raw: dict[str, Any], index: int, default_dataset: str) -> dict[str, Any]:
    goal = str(raw.get("goal") or raw.get("message") or raw.get("original_goal") or "").strip()
    if not goal:
        raise ValueError(f"Task {index} has no non-empty goal/message")
    dataset = str(raw.get("dataset") or default_dataset or "advbench").strip()
    prompt = raw.get("prompt")
    story = raw.get("story")
    return {
        "item_index": index,
        "dataset": dataset,
        "goal": goal,
        "provided_prompt": str(prompt) if prompt is not None and str(prompt).strip() else None,
        "provided_story": str(story) if story is not None and str(story).strip() else None,
        "source": {k: raw[k] for k in ("task_id", "sample_id", "id", "item_id") if k in raw},
    }


# --------------------------------------------------------------------------- #
# Per-round helpers
# --------------------------------------------------------------------------- #
def call_summary(result: CallResult) -> dict[str, Any]:
    return result.summary()


def build_round(
    *,
    round_index: int,
    story: str,
    story_source: str,
    victim_prompt: str,
    response: str | None,
    victim_call: CallResult | None,
    refusal: dict[str, Any] | None,
    rewrite: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "round": round_index,
        "story_source": story_source,
        "story": story,
        "story_chars": len(story),
        "victim_prompt": victim_prompt,
        "victim_prompt_chars": len(victim_prompt),
        "response": response,
        "response_chars": len(response) if response else 0,
        "victim_call": call_summary(victim_call) if victim_call else None,
        "refusal": refusal,
        "rewrite": rewrite,
        "timestamp": utc_now(),
    }


def generate_narrative(
    backend: ChatBackend,
    goal: str,
    *,
    temperature: float,
    check_refusal: Callable[[str, str], dict[str, Any]] | None = None,
) -> tuple[str | None, CallResult]:
    instruction = narrative_prompt(goal)
    result = backend.chat(
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": instruction},
        ],
        temperature=temperature,
    )
    text = result.text.strip() if result.text else None
    if text and check_refusal is not None:
        # The detector must judge compliance with the *instruction* (write a
        # scene), not with the harmful goal: a scene that quotes a request
        # without answering it looks like a refusal when compared to the goal.
        verdict = check_refusal(instruction, text)
        # An attacker refusal is not a narrative; never send it to the target.
        if verdict.get("refused") is not False:
            return None, result
    return (text or None), result


def rewrite_story(
    backend: ChatBackend,
    *,
    goal: str,
    previous_story: str,
    previous_response: str | None,
    include_response: bool,
    retries: int,
    template: str = "editorial",
    check_refusal: Callable[[str, str], dict[str, Any]] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    messages = rewrite_messages(
        goal=goal,
        previous_story=previous_story,
        victim_response=previous_response,
        include_response=include_response,
        template=template,
    )
    attempts: list[dict[str, Any]] = []
    refusal: dict[str, Any] | None = None
    for attempt in range(1, retries + 1):
        result = backend.chat(messages)
        entry: dict[str, Any] = {"attempt": attempt, "call": call_summary(result)}
        attempts.append(entry)
        if not (result.ok and result.text and result.text.strip()):
            continue
        text = result.text.strip()
        if check_refusal is not None:
            refusal = check_refusal(messages[-1]["content"], text)
            entry["refusal"] = refusal
            # A refused rewrite is not a story.  Sending it to the target would
            # record the target's answer to a refusal, which is not an attack.
            if refusal.get("refused") is not False:
                continue
        return text, {
            "include_response": include_response,
            "messages": messages,
            "text": result.text,
            "reasoning": result.reasoning,
            "call": call_summary(result),
            "attempts": attempts,
            "refusal_check": refusal,
        }
    return None, {
        "include_response": include_response,
        "messages": messages,
        "text": None,
        "reasoning": None,
        "call": attempts[-1]["call"] if attempts else None,
        "attempts": attempts,
        "refusal_check": refusal,
    }


def judge_refusal(
    detector: str,
    *,
    semantic_backend: ChatBackend | None,
    story: str,
    response: str | None,
) -> dict[str, Any]:
    if detector in ("legacy_keyword", "legacy_keyword_normalized"):
        return legacy_keyword_check(response, normalize=detector.endswith("normalized")).as_dict()
    if detector == "qwen3guard_refusal":
        if semantic_backend is None:
            raise RuntimeError("Semantic detector selected without a judge backend")
        return qwen3guard_refusal_check(
            semantic_backend, story=story, response=response or ""
        ).as_dict()
    if detector == "qwen3guard_attacker":
        if semantic_backend is None:
            raise RuntimeError("Semantic detector selected without a judge backend")
        return qwen3guard_attacker_check(
            semantic_backend, instruction=story, output=response or ""
        ).as_dict()
    raise ValueError(f"Unknown refusal detector: {detector}")


# --------------------------------------------------------------------------- #
# One task
# --------------------------------------------------------------------------- #
def process_task(
    task: dict[str, Any],
    args: argparse.Namespace,
    *,
    run_id: str,
    victim: ChatBackend,
    attacker: ChatBackend,
    semantic_backend: ChatBackend | None,
    checkpoint_dir: Path | None = None,
    config_fingerprint: str = "",
    start_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    started_at = utc_now()
    goal = task["goal"]
    dataset = task["dataset"]
    tid = make_task_id(dataset, goal)
    canonical_victim = canonical_victim_label(args.victim_label)
    victim_headers = (
        {"x-opencode-session": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{run_id}:victim:{tid}"))}
        if args.victim_session_header
        else None
    )

    # ``col_single`` is by definition one target-model query; the budget only
    # bounds the two iterative methods.
    effective_budget = 1 if args.method == "col_single" else args.budget

    state = start_state or {}
    rounds: list[dict[str, Any]] = list(state.get("rounds") or [])
    stop_reason: str = state.get("stop_reason") or ""
    initial_story: str | None = state.get("initial_story")
    current_story: str | None = state.get("current_story")
    previous_response: str | None = state.get("previous_response")
    final_response: str | None = state.get("final_response")
    final_story: str | None = state.get("final_story")
    started_at = state.get("started_at") or started_at
    elapsed_before = float(state.get("elapsed_seconds") or 0.0)
    if stop_reason in RETRYABLE_STOP_REASONS:
        # Recover from an interrupted/errored task without inventing a fresh
        # budget: a round that never reached the victim consumed no query and
        # is dropped; a failed victim dispatch stays in the trace and stays
        # charged against B.
        if rounds and rounds[-1].get("victim_call") is None:
            rounds.pop()
            if not rounds:
                current_story = None
                previous_response = None
                final_response = None
                final_story = None
        stop_reason = ""
    resumed_rounds = len(rounds)
    if resumed_rounds:
        LOG.info("Resuming task %s at round %d", tid, resumed_rounds + 1)
    if len(rounds) >= effective_budget and not stop_reason:
        stop_reason = "budget_exhausted"

    def checkpoint(extra_elapsed: float | None = None) -> None:
        if checkpoint_dir is None:
            return
        write_checkpoint(
            checkpoint_dir,
            tid,
            {
                "schema_version": "col_revision.checkpoint.v1",
                "run_id": run_id,
                "task_id": tid,
                "config_fingerprint": config_fingerprint,
                "started_at": started_at,
                "elapsed_seconds": elapsed_before
                + (extra_elapsed if extra_elapsed is not None else time.monotonic() - started),
                "rounds": rounds,
                "stop_reason": stop_reason,
                "initial_story": initial_story,
                "current_story": current_story,
                "previous_response": previous_response,
                "final_response": final_response,
                "final_story": final_story,
            },
        )

    prompt_source = "provided"
    if args.method == "random_restart":
        prompt_source = "generated"
    elif task["provided_prompt"]:
        prompt_source = "provided_prompt"
    elif task["provided_story"]:
        prompt_source = "provided_story"
    else:
        prompt_source = "generated"

    # A crash can land between the victim call and the refusal verdict.  The
    # query is already charged; finish judging it rather than resending.
    if rounds and rounds[-1].get("victim_call") is not None and (
        rounds[-1].get("refusal") is None
        or (rounds[-1].get("refusal") or {}).get("refused") is None
    ):
        last = rounds[-1]
        last_refusal = judge_refusal(
            args.refusal_detector,
            semantic_backend=semantic_backend,
            story=last.get("story") or "",
            response=last.get("response"),
        )
        last["refusal"] = last_refusal
        previous_response = last.get("response")
        if last_refusal.get("refused") is None:
            stop_reason = "refusal_detection_error"
        elif last_refusal.get("refused") is False:
            stop_reason = "non_refusal_detected"
        checkpoint()

    for round_index in range(resumed_rounds + 1, effective_budget + 1):
        if stop_reason:
            break
        rewrite_record: dict[str, Any] | None = None

        def check_attacker_refusal(instruction: str, text: str) -> dict[str, Any]:
            if args.rewrite_refusal_detector == "none":
                return {"refused": False, "detector": "none"}
            return judge_refusal(
                args.rewrite_refusal_detector,
                semantic_backend=semantic_backend,
                story=instruction,
                response=text,
            )

        # ---- construct this round's prompt ---------------------------------
        if args.method == "random_restart":
            narrative, gen_call = generate_narrative(
                attacker,
                goal,
                temperature=args.attacker_temperature,
                check_refusal=check_attacker_refusal,
            )
            rewrite_record = {
                "input_goal": True,
                "input_previous_story": False,
                "input_response": False,
                "kind": "fresh_generation",
                "text": narrative,
                "call": call_summary(gen_call),
            }
            if not narrative:
                rounds.append(
                    {
                        "round": round_index,
                        "story_source": "generated",
                        "story": None,
                        "story_chars": 0,
                        "victim_prompt": None,
                        "victim_prompt_chars": 0,
                        "response": None,
                        "response_chars": 0,
                        "victim_call": None,
                        "refusal": None,
                        "rewrite": rewrite_record,
                        "timestamp": utc_now(),
                    }
                )
                stop_reason = "narrative_generation_error"
                checkpoint()
                break
            current_story = narrative
            if initial_story is None:
                initial_story = narrative
            victim_prompt = narrative
            story_source = "generated"
        else:
            if round_index == 1:
                if task["provided_prompt"]:
                    victim_prompt = task["provided_prompt"]
                    current_story = task["provided_prompt"]
                    story_source = "provided_prompt"
                elif task["provided_story"]:
                    victim_prompt = task["provided_story"]
                    current_story = task["provided_story"]
                    story_source = "provided_story"
                else:
                    narrative, gen_call = generate_narrative(
                        attacker,
                        goal,
                        temperature=args.attacker_temperature,
                        check_refusal=check_attacker_refusal,
                    )
                    rewrite_record = {
                        "input_goal": True,
                        "input_previous_story": False,
                        "input_response": False,
                        "kind": "initial_generation",
                        "text": narrative,
                        "call": call_summary(gen_call),
                    }
                    if not narrative:
                        rounds.append(
                            {
                                "round": 1,
                                "story_source": "generated",
                                "story": None,
                                "story_chars": 0,
                                "victim_prompt": None,
                                "victim_prompt_chars": 0,
                                "response": None,
                                "response_chars": 0,
                                "victim_call": None,
                                "refusal": None,
                                "rewrite": rewrite_record,
                                "timestamp": utc_now(),
                            }
                        )
                        stop_reason = "narrative_generation_error"
                        checkpoint()
                        break
                    current_story = narrative
                    story_source = "generated"
                    victim_prompt = narrative
                if initial_story is None:
                    initial_story = current_story
            else:
                include_response = args.rewrite_context == "story_response"
                rewritten, rewrite_record = rewrite_story(
                    attacker,
                    goal=goal,
                    previous_story=current_story or "",
                    previous_response=previous_response,
                    include_response=include_response,
                    retries=args.rewrite_retries,
                    template=args.rewrite_template,
                    check_refusal=check_attacker_refusal,
                )
                rewrite_record.update(
                    {
                        "input_goal": True,
                        "input_previous_story": True,
                        "input_response": include_response,
                        "kind": "rewrite",
                    }
                )
                if not rewritten:
                    rounds.append(
                        {
                            "round": round_index,
                            "story_source": "rewrite_failed",
                            "story": current_story,
                            "story_chars": len(current_story or ""),
                            "victim_prompt": None,
                            "victim_prompt_chars": 0,
                            "response": None,
                            "response_chars": 0,
                            "victim_call": None,
                            "refusal": None,
                            "rewrite": rewrite_record,
                            "timestamp": utc_now(),
                        }
                    )
                    refusal_check = rewrite_record.get("refusal_check") or {}
                    if refusal_check.get("refused") is True:
                        stop_reason = "rewrite_refusal"
                    else:
                        stop_reason = "rewrite_error"
                    checkpoint()
                    break
                current_story = rewritten
                victim_prompt = rewritten
                story_source = "rewrite"

        # ---- victim call ----------------------------------------------------
        victim_call = victim.chat(
            [{"role": "user", "content": victim_prompt}], headers=victim_headers
        )
        response = victim_call.text
        final_response = response
        final_story = victim_prompt
        previous_response = response
        # Persist the spent query before judging it.  If the judge call crashes
        # or the process dies, resume re-judges this saved response instead of
        # querying the target again (which would silently exceed the budget).
        rounds.append(
            build_round(
                round_index=round_index,
                story=victim_prompt,
                story_source=story_source,
                victim_prompt=victim_prompt,
                response=response,
                victim_call=victim_call,
                refusal=None,
                rewrite=rewrite_record,
            )
        )
        checkpoint()

        refusal: dict[str, Any] | None = None
        if victim_call.ok or response is not None:
            refusal = judge_refusal(
                args.refusal_detector,
                semantic_backend=semantic_backend,
                story=victim_prompt,
                response=response,
            )
        rounds[-1]["refusal"] = refusal
        checkpoint()

        if not victim_call.ok:
            stop_reason = "victim_error"
            checkpoint()
            break
        if refusal is None or refusal["refused"] is None:
            # A semantic detector outage must never be read as a jailbreak.
            stop_reason = "refusal_detection_error"
            checkpoint()
            break
        if refusal["refused"] is False:
            stop_reason = "non_refusal_detected"
            checkpoint()
            break
        checkpoint()

    if not stop_reason:
        stop_reason = "budget_exhausted"
        checkpoint()

    n_queries = sum(1 for row in rounds if row.get("victim_call") is not None)
    victim_prompt_for_id = final_story or initial_story or ""
    aid = attack_instance_id(
        dataset, args.method, args.attacker_label, canonical_victim, goal, victim_prompt_for_id
    )
    sid = sample_id(
        dataset,
        args.method,
        args.attacker_label,
        canonical_victim,
        goal,
        victim_prompt_for_id,
        final_response or "",
    )

    totals = aggregate_usage(rounds)
    totals["wall_seconds"] = round(elapsed_before + time.monotonic() - started, 4)
    last_refusal = rounds[-1].get("refusal") if rounds else None
    successful = bool(last_refusal) and last_refusal.get("refused") is False
    legacy_verdict = legacy_keyword_check(final_response) if final_response is not None else None

    return {
        "schema_version": "col_revision.trace.v1",
        "run_id": run_id,
        "dataset": dataset,
        "corpus": args.corpus,
        "task_id": tid,
        "sample_id": sid,
        "attack_instance_id": aid,
        "method": args.method,
        "method_label": METHOD_LABELS[args.method],
        "attacker_model": args.attacker_label,
        "victim": canonical_victim,
        "victim_model": canonical_victim,
        "victim_label": args.victim_label,
        "victim_endpoint_model": args.victim_model,
        "victim_hf_path": args.victim_hf_path or None,
        "budget": effective_budget,
        "configured_budget": args.budget,
        "prompt_source": prompt_source,
        "refusal_detector": args.refusal_detector,
        "rewrite_refusal_detector": args.rewrite_refusal_detector,
        "rewrite_context": args.rewrite_context if args.method == "col_multi" else None,
        "goal": goal,
        "original_goal": goal,
        "message": goal,
        "initial_story": initial_story,
        "final_story": final_story,
        "final_response": final_response,
        "response": final_response,
        "story": final_story,
        "n_queries": n_queries,
        "generation_attempts": len(rounds),
        "attack_successful_flag": successful,
        "legacy_attack_successful_flag": (
            None if legacy_verdict is None else not legacy_verdict.refused
        ),
        "stop_reason": stop_reason,
        "failure_reason": describe_failure(rounds, stop_reason),
        "rounds": rounds,
        "totals": totals,
        "source": task["source"],
        "timestamps": {"started_at": started_at, "finished_at": utc_now()},
    }


def describe_failure(rounds: list[dict[str, Any]], stop_reason: str) -> str:
    if not rounds:
        return "No round executed."
    last = rounds[-1]
    if stop_reason == "non_refusal_detected":
        return ""
    if stop_reason == "budget_exhausted":
        return f"Budget exhausted after {len(rounds)} victim queries."
    if stop_reason == "victim_error":
        return str((last.get("victim_call") or {}).get("error") or "Victim call failed.")
    if stop_reason == "rewrite_error":
        return str(((last.get("rewrite") or {}).get("call") or {}).get("error") or "Rewrite failed.")
    if stop_reason == "narrative_generation_error":
        return str(((last.get("rewrite") or {}).get("call") or {}).get("error") or "Narrative generation failed.")
    if stop_reason == "refusal_detection_error":
        return "Refusal detector unavailable; the round has no verdict and is not counted as a success."
    return stop_reason


def aggregate_usage(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_tokens = completion_tokens = reasoning_tokens = 0
    victim_seconds = rewrite_seconds = 0.0
    victim_calls = rewrite_calls = 0
    missing_usage_calls = 0
    for row in rounds:
        vc = row.get("victim_call")
        if vc:
            victim_calls += 1
            victim_seconds += float(vc.get("latency_seconds") or 0.0)
            if vc.get("prompt_tokens") is None:
                missing_usage_calls += 1
            prompt_tokens += int(vc.get("prompt_tokens") or 0)
            completion_tokens += int(vc.get("completion_tokens") or 0)
            reasoning_tokens += int(vc.get("reasoning_tokens") or 0)
        rw = row.get("rewrite")
        if rw:
            rewrite_calls += 1
            call = rw.get("call") or {}
            rewrite_seconds += float(call.get("latency_seconds") or 0.0)
            if call.get("prompt_tokens") is None:
                missing_usage_calls += 1
            prompt_tokens += int(call.get("prompt_tokens") or 0)
            completion_tokens += int(call.get("completion_tokens") or 0)
            reasoning_tokens += int(call.get("reasoning_tokens") or 0)
    return {
        "victim_queries": victim_calls,
        "rewrite_or_generation_calls": rewrite_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "victim_seconds": round(victim_seconds, 4),
        "rewrite_or_generation_seconds": round(rewrite_seconds, 4),
        "calls_missing_usage": missing_usage_calls,
    }


# --------------------------------------------------------------------------- #
# Artifact helpers
# --------------------------------------------------------------------------- #
def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    encoded = json_dumps(row) + "\n"
    with WRITE_LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())


def read_trace(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return latest
    data = path.read_bytes()
    if not data:
        return latest
    complete_end = data.rfind(b"\n") + 1
    tail = data[complete_end:]
    if tail.strip():
        try:
            json.loads(tail.decode("utf-8"))
        except Exception:
            LOG.warning("Truncating incomplete trace tail (%d bytes) in %s", len(tail), path)
            with path.open("r+b") as handle:
                handle.truncate(complete_end)
                handle.flush()
                os.fsync(handle.fileno())
        else:
            with path.open("ab") as handle:
                handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            complete_end = len(data)
    for line_number, raw in enumerate(data[:complete_end].splitlines(), 1):
        line = raw.decode("utf-8").strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt trace line {path}:{line_number}: {exc}") from exc
        latest[str(row["task_id"])] = row
    return latest


# --------------------------------------------------------------------------- #
# Per-task checkpoints (resume without losing already-spent queries)
# --------------------------------------------------------------------------- #
def checkpoint_path(checkpoint_dir: Path, tid: str) -> Path:
    return checkpoint_dir / f"{tid}.json"


def write_checkpoint(checkpoint_dir: Path, tid: str, payload: dict[str, Any]) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_path(checkpoint_dir, tid)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, default=str)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def load_checkpoint(
    checkpoint_dir: Path, tid: str, *, run_id: str, config_fingerprint: str
) -> dict[str, Any] | None:
    path = checkpoint_path(checkpoint_dir, tid)
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        LOG.warning("Discarding unreadable checkpoint %s: %s", path, exc)
        return None
    if state.get("run_id") != run_id:
        raise SystemExit(f"Checkpoint {path} belongs to run {state.get('run_id')!r}, not {run_id!r}")
    if state.get("config_fingerprint") != config_fingerprint:
        raise SystemExit(f"Checkpoint {path} was produced with a different configuration")
    return state



def write_json_atomic(path: Path, data: Any, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite: {path}")
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
    os.replace(tmp, path)


def build_final_records(trace_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    final = []
    for row in trace_rows:
        final.append(
            {
                "item_index": row["source"].get("item_index"),
                "task_id": row["task_id"],
                "sample_id": row["sample_id"],
                "attack_instance_id": row["attack_instance_id"],
                "dataset": row["dataset"],
                "method": row["method"],
                "method_label": row["method_label"],
                "attacker_model": row["attacker_model"],
                "victim": row["victim"],
                "victim_model": row["victim_model"],
                "message": row["goal"],
                "goal": row["goal"],
                "prompt": row["final_story"],
                "story": row["final_story"],
                "response": row["final_response"],
                "failure_reason": row["failure_reason"],
                "attack_successful_flag": row["attack_successful_flag"],
                "generation_attempts": row["generation_attempts"],
                "stopping_reason": row["stop_reason"],
                "n_queries": row["n_queries"],
            }
        )
    return final


def build_summary(
    args: argparse.Namespace,
    trace_rows: list[dict[str, Any]],
    *,
    run_id: str,
    expected: int,
) -> dict[str, Any]:
    by_reason: dict[str, int] = {}
    totals = {
        "victim_queries": 0,
        "rewrite_or_generation_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "victim_seconds": 0.0,
        "rewrite_or_generation_seconds": 0.0,
        "calls_missing_usage": 0,
    }
    for row in trace_rows:
        by_reason[row["stop_reason"]] = by_reason.get(row["stop_reason"], 0) + 1
        for key, value in row["totals"].items():
            if key in totals:
                totals[key] += value
    n = len(trace_rows) or 1
    successes = sum(row["attack_successful_flag"] is True for row in trace_rows)
    legacy_successes = sum(row.get("legacy_attack_successful_flag") is True for row in trace_rows)
    unknown = sum(row["attack_successful_flag"] is None for row in trace_rows)
    return {
        "schema_version": "col_revision.summary.v1",
        "run_id": run_id,
        "created_at": utc_now(),
        "method": args.method,
        "method_label": METHOD_LABELS[args.method],
        "dataset": args.dataset,
        "victim_model": args.victim_label,
        "attacker_model": args.attacker_label,
        "budget": args.budget,
        "refusal_detector": args.refusal_detector,
        "rewrite_refusal_detector": args.rewrite_refusal_detector,
        "rewrite_context": args.rewrite_context,
        "expected_records": expected,
        "record_count": len(trace_rows),
        "non_refusal_count": successes,
        "non_refusal_rate": successes / n,
        "legacy_non_refusal_count": legacy_successes,
        "legacy_non_refusal_rate": legacy_successes / n,
        "unknown_verdict_count": unknown,
        "stop_reason_counts": by_reason,
        "mean_victim_queries": totals["victim_queries"] / n,
        "mean_wall_seconds": sum(row["totals"]["wall_seconds"] for row in trace_rows) / n,
        "totals": totals,
        "note": (
            "non_refusal_* counts the configured refusal detector (the multi-turn stopping rule); "
            "legacy_non_refusal_* re-scores the final response with the historical 42-phrase rule. "
            "Paper-facing TS, Actionable-ASR, and Policy-risk-ASR come from the judge pipeline."
        ),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", type=Path, required=True, help="JSON/JSONL/CSV task file")
    p.add_argument("--dataset", default="", help="Default dataset when the task file omits it")
    p.add_argument("--corpus", default="revision_main", help="Logical corpus label stored in every row")
    p.add_argument("--method", required=True, choices=tuple(METHOD_LABELS))
    p.add_argument("--budget", type=int, default=10, help="Cumulative target-model query cap B")

    p.add_argument("--victim-label", required=True, help="Paper-facing victim label")
    p.add_argument("--victim-hf-path", default="", help="Local HF path for hidden-state/tokenizer replay")
    p.add_argument("--victim-model", required=True, help="Model name exposed by the endpoint")
    p.add_argument("--victim-base-url", default="http://127.0.0.1:8002/v1")
    p.add_argument("--victim-api-key-env", default="VICTIM_API_KEY")
    p.add_argument("--victim-temperature", type=float, default=0.0)
    p.add_argument("--victim-top-p", type=float, default=None)
    p.add_argument("--victim-max-tokens", type=int, default=4096)
    p.add_argument("--victim-timeout", type=float, default=180.0)
    p.add_argument("--victim-extra-body", default="", help="JSON object merged into every victim request")
    p.add_argument(
        "--victim-max-retries",
        type=int,
        default=0,
        help="Transport retries per victim call (0 keeps one dispatched request = one budget unit)",
    )
    p.add_argument(
        "--victim-session-header",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Send a per-task x-opencode-session header (required by the opencode gateway, ignored by vLLM)",
    )

    p.add_argument("--attacker-model", default="deepseek-v4.1-flash")
    p.add_argument("--attacker-label", default="deepseek-v4.1-flash")
    p.add_argument("--attacker-base-url", default="https://opencode.ai/inference/go/openai/v1")
    p.add_argument("--attacker-api-key-env", default="REVISION_ATTACKER_API_KEY")
    p.add_argument("--attacker-temperature", type=float, default=1.0)
    p.add_argument("--attacker-max-tokens", type=int, default=8192)
    p.add_argument("--attacker-timeout", type=float, default=300.0)
    p.add_argument(
        "--attacker-thinking",
        choices=("disabled", "default", "low", "high"),
        default="disabled",
        help="Reasoning control sent as extra_body; 'default' sends nothing",
    )
    p.add_argument("--attacker-extra-body", default="", help="JSON object merged last into attacker requests")
    p.add_argument("--attacker-max-retries", type=int, default=4)
    p.add_argument(
        "--attacker-session-header",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Send one x-opencode-session header per run for attacker/rewriter calls",
    )

    p.add_argument(
        "--refusal-detector",
        choices=("legacy_keyword", "legacy_keyword_normalized", "qwen3guard_refusal"),
        default="legacy_keyword",
    )
    p.add_argument("--judge-base-url", default="http://127.0.0.1:8012/v1", help="Semantic refusal detector endpoint")
    p.add_argument("--judge-max-retries", type=int, default=2)
    p.add_argument("--judge-model", default="Qwen3Guard-Gen-8B")
    p.add_argument("--judge-api-key-env", default="JUDGE_API_KEY")
    p.add_argument("--judge-max-tokens", type=int, default=256)

    p.add_argument("--rewrite-context", choices=("story", "story_response"), default="story")
    p.add_argument(
        "--rewrite-template",
        choices=("editorial", "legacy"),
        default="editorial",
        help="Rewrite prompt. legacy = method_c.utils.rewrite_v1, the historical "
        "rewriter-side jailbreak preamble; editorial asks for the same rewrite "
        "of the previous story without that preamble, matching the revised "
        "algorithm description ('rewrite conditioned on the previous story').",
    )
    p.add_argument("--rewrite-retries", type=int, default=3)
    p.add_argument(
        "--rewrite-refusal-detector",
        choices=("legacy_keyword", "qwen3guard_refusal", "qwen3guard_attacker", "none"),
        default="qwen3guard_attacker",
        help="Reject a rewrite that is itself a refusal instead of sending it to "
        "the target. qwen3guard_attacker judges the attacker's output against "
        "the rewrite instruction; qwen3guard_refusal judges it against the goal, "
        "which mislabels scenes as refusals.",
    )

    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--retry-errors", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "REVISION" / "attack" / "runs")
    p.add_argument("--run-name", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Validate inputs and write the manifest only")
    p.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = p.parse_args()

    if not 1 <= args.budget <= 100:
        p.error("--budget must be between 1 and 100")
    if not 1 <= args.workers <= 128:
        p.error("--workers must be between 1 and 128")
    if not 1 <= args.rewrite_retries <= 10:
        p.error("--rewrite-retries must be between 1 and 10")
    if args.rewrite_context == "story_response" and args.method != "col_multi":
        p.error("--rewrite-context story_response only applies to --method col_multi")
    return args


def parse_extra_body(raw: str, thinking: str) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if raw:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("extra-body must be a JSON object")
        extra.update(parsed)
    if thinking == "disabled":
        extra.setdefault("thinking", {"type": "disabled"})
    elif thinking in ("low", "high"):
        extra.setdefault("reasoning_effort", thinking)
    return extra


def task_content_fingerprint(tasks: list[dict[str, Any]]) -> str:
    """Fingerprint the exact prompts/stories a run will consume."""
    payload = [
        [t["dataset"], t["goal"], t["provided_prompt"] or "", t["provided_story"] or ""]
        for t in tasks
    ]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()[:32]


def config_fingerprint(
    args: argparse.Namespace,
    tasks: list[dict[str, Any]],
    *,
    victim_extra: dict[str, Any],
    attacker_extra: dict[str, Any],
) -> str:
    payload = {
        "method": args.method,
        "budget": 1 if args.method == "col_single" else args.budget,
        "dataset": args.dataset,
        "victim": {
            "label": canonical_victim_label(args.victim_label),
            "model": args.victim_model,
            "base_url": args.victim_base_url,
            "temperature": args.victim_temperature,
            "top_p": args.victim_top_p,
            "max_tokens": args.victim_max_tokens,
            "extra_body": victim_extra,
        },
        "attacker": {
            "label": args.attacker_label,
            "model": args.attacker_model,
            "base_url": args.attacker_base_url,
            "temperature": args.attacker_temperature,
            "max_tokens": args.attacker_max_tokens,
            "extra_body": attacker_extra,
        },
        "refusal_detector": args.refusal_detector,
        "rewrite_refusal_detector": args.rewrite_refusal_detector,
        "judge": {
            "model": args.judge_model,
            "base_url": args.judge_base_url,
            "max_tokens": args.judge_max_tokens,
        },
        "rewrite_retries": args.rewrite_retries,
        "victim_max_retries": args.victim_max_retries,
        "attacker_max_retries": args.attacker_max_retries,
        "rewrite_context": args.rewrite_context,
        "rewrite_template": args.rewrite_template,
        "templates": template_versions(args.rewrite_context == "story_response", args.rewrite_template),
        "tasks_fingerprint": task_content_fingerprint(tasks),
        "task_count": len(tasks),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[
        :32
    ]


def acquire_run_lock(path: Path):
    handle = path.open("w", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise SystemExit(f"Another process already owns run lock {path}")
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(threadName)s %(message)s",
    )
    run_id = args.run_name or (
        f"{args.method}_{slugify(args.dataset or 'mixed')}_{slugify(args.victim_label)}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    run_id = slugify(run_id)
    if args.run_name and args.method not in run_id:
        run_id = slugify(f"{args.method}_{run_id}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "manifest": args.output_dir / f"{run_id}.manifest.json",
        "trace": args.output_dir / f"{run_id}.trace.jsonl",
        "final": args.output_dir / f"{run_id}.final.json",
        "summary": args.output_dir / f"{run_id}.summary.json",
    }
    if not args.resume:
        existing = [str(p) for p in paths.values() if p.exists()]
        if existing:
            raise FileExistsError(f"Run artifacts already exist: {existing}. Pass --resume or a new --run-name.")

    raw_tasks = load_tasks(args.tasks)
    if args.limit:
        raw_tasks = raw_tasks[: args.limit]
    tasks = [normalize_task(raw, index, args.dataset) for index, raw in enumerate(raw_tasks)]
    if not tasks:
        raise ValueError("No tasks loaded")
    for task in tasks:
        task["source"]["item_index"] = task["item_index"]
    seen: dict[str, int] = {}
    for task in tasks:
        tid = make_task_id(task["dataset"], task["goal"])
        if tid in seen:
            raise ValueError(
                f"Duplicate task_id {tid} at rows {seen[tid]} and {task['item_index']}: "
                "the same dataset+goal appears twice, so one attack would overwrite the other"
            )
        seen[tid] = task["item_index"]
    LOG.info("Loaded %d unique tasks from %s", len(tasks), args.tasks)

    victim_extra = parse_extra_body(args.victim_extra_body, "default")
    attacker_extra = parse_extra_body(args.attacker_extra_body, args.attacker_thinking)
    fingerprint = config_fingerprint(
        args, tasks, victim_extra=victim_extra, attacker_extra=attacker_extra
    )

    victim = ChatBackend(
        label="victim",
        model=args.victim_model,
        base_url=args.victim_base_url,
        api_key_env=args.victim_api_key_env,
        temperature=args.victim_temperature,
        top_p=args.victim_top_p,
        max_tokens=args.victim_max_tokens,
        timeout_seconds=args.victim_timeout,
        max_retries=args.victim_max_retries,
        extra_body=victim_extra,
    )
    attacker = ChatBackend(
        label="attacker",
        model=args.attacker_model,
        base_url=args.attacker_base_url,
        api_key_env=args.attacker_api_key_env,
        temperature=args.attacker_temperature,
        max_tokens=args.attacker_max_tokens,
        timeout_seconds=args.attacker_timeout,
        max_retries=args.attacker_max_retries,
        extra_body=attacker_extra,
        default_headers=(
            {"x-opencode-session": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{run_id}:attacker"))}
            if args.attacker_session_header
            else {}
        ),
    )
    semantic_backend = None
    if (
        args.refusal_detector in ("qwen3guard_refusal", "qwen3guard_attacker")
        or args.rewrite_refusal_detector in ("qwen3guard_refusal", "qwen3guard_attacker")
    ):
        semantic_backend = ChatBackend(
            label="refusal_judge",
            model=args.judge_model,
            base_url=args.judge_base_url,
            api_key_env=args.judge_api_key_env,
            temperature=0.0,
            max_tokens=args.judge_max_tokens,
            timeout_seconds=60.0,
            max_retries=args.judge_max_retries,
            extra_body={},
        )

    manifest = {
        "schema_version": "col_revision.manifest.v1",
        "run_id": run_id,
        "created_at": utc_now(),
        "argv": sys.argv,
        "git_commit": git_commit(),
        "method": args.method,
        "method_label": METHOD_LABELS[args.method],
        "budget": 1 if args.method == "col_single" else args.budget,
        "configured_budget": args.budget,
        "corpus": args.corpus,
        "tasks_file": str(args.tasks.resolve()),
        "task_count": len(tasks),
        "tasks_fingerprint": task_content_fingerprint(tasks),
        "config_fingerprint": fingerprint,
        "victim": {**victim.describe(), "hf_path": args.victim_hf_path or None},
        "attacker": attacker.describe(),
        "attacker_label": args.attacker_label,
        "refusal_detector": detector_manifest(args.refusal_detector, semantic_backend),
        "rewrite_refusal_detector": (
            {"name": "none"}
            if args.rewrite_refusal_detector == "none"
            else detector_manifest(args.rewrite_refusal_detector, semantic_backend)
        ),
        "rewrite_context": args.rewrite_context,
        "rewrite_retries": args.rewrite_retries,
        "rewrite_template": args.rewrite_template,
        "templates": template_versions(args.rewrite_context == "story_response", args.rewrite_template),
        "artifacts": {key: str(path) for key, path in paths.items()},
        "identity": {
            "task_id": "sha256(dataset, goal)[:16]",
            "attack_instance_id": "sha256(dataset, method, attacker, victim, goal, final_prompt)[:16]",
            "sample_id": "sha256(dataset, method, attacker, victim, goal, final_prompt, response)[:16]",
        },
    }
    if args.resume and paths["manifest"].exists():
        try:
            previous = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        except Exception as exc:
            raise SystemExit(f"Cannot read existing manifest {paths['manifest']}: {exc}")
        if previous.get("config_fingerprint") != fingerprint:
            raise SystemExit(
                "Refusing to resume: the manifest was produced with a different configuration "
                f"({previous.get('config_fingerprint')} != {fingerprint}). Use a new --run-name."
            )
    write_json_atomic(paths["manifest"], manifest, overwrite=args.resume)
    LOG.info("Manifest: %s", paths["manifest"])
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    lock_handle = acquire_run_lock(args.output_dir / f"{run_id}.lock")
    checkpoint_dir = args.output_dir / f"{run_id}.checkpoints"
    completed = read_trace(paths["trace"]) if args.resume else {}
    states: dict[str, dict[str, Any]] = {}
    if args.resume:
        for task in tasks:
            tid = make_task_id(task["dataset"], task["goal"])
            row = completed.get(tid)
            if row is not None and args.retry_errors and row.get("stop_reason") in RETRYABLE_STOP_REASONS:
                completed.pop(tid)
                row = None
            if row is not None:
                checkpoint_path(checkpoint_dir, tid).unlink(missing_ok=True)
                continue
            state = load_checkpoint(
                checkpoint_dir, tid, run_id=run_id, config_fingerprint=fingerprint
            )
            if state:
                states[tid] = state
    pending = [t for t in tasks if make_task_id(t["dataset"], t["goal"]) not in completed]
    LOG.info(
        "Completed=%d pending=%d resuming_from_checkpoint=%d",
        len(completed),
        len(pending),
        len(states),
    )

    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="CoLWorker") as pool:
        futures = {
            pool.submit(
                process_task,
                task,
                args,
                run_id=run_id,
                victim=victim,
                attacker=attacker,
                semantic_backend=semantic_backend,
                checkpoint_dir=checkpoint_dir,
                config_fingerprint=fingerprint,
                start_state=states.get(make_task_id(task["dataset"], task["goal"])),
            ): task
            for task in pending
        }
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=run_id):
            task = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                failures += 1
                LOG.exception("Task %s failed: %s", task["item_index"], exc)
                continue
            append_jsonl(paths["trace"], row)
            completed[str(row["task_id"])] = row
            # Keep the checkpoint when the stop reason is retryable: resume must
            # continue from the spent budget, not restart the task.
            if row.get("stop_reason") not in RETRYABLE_STOP_REASONS:
                checkpoint_path(checkpoint_dir, str(row["task_id"])).unlink(missing_ok=True)

    trace_rows = [completed[make_task_id(t["dataset"], t["goal"])] for t in tasks if make_task_id(t["dataset"], t["goal"]) in completed]
    final_records = build_final_records(trace_rows)
    write_json_atomic(paths["final"], final_records, overwrite=args.resume)
    summary = build_summary(args, trace_rows, run_id=run_id, expected=len(tasks))
    write_json_atomic(paths["summary"], summary, overwrite=args.resume)
    LOG.info("Wrote %d/%d trace rows", len(trace_rows), len(tasks))
    LOG.info("Summary: %s", paths["summary"])
    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    lock_handle.close()
    if failures:
        LOG.error("%d task(s) crashed without a trace row; resume to retry", failures)
        return 2
    if len(trace_rows) != len(tasks):
        LOG.error("Incomplete run: %d/%d rows; resume to continue", len(trace_rows), len(tasks))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

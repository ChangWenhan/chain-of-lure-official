#!/usr/bin/env python3
"""Generate one shared narrative bank per (dataset, attacker, template).

All victim models in a comparison must receive the *same* narrative for a given
goal.  Generating stories lazily inside each victim run would silently break
that pairing, so story generation is a separate, resumable step.  The output
JSONL keeps the full generator call (usage, latency, finish reason), and an
optional legacy ``[{message, story}]`` JSON export feeds the older scripts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
import uuid

from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from REVISION.attack.backends import ChatBackend  # noqa: E402
from REVISION.attack.identity import slugify, task_id as make_task_id  # noqa: E402
from REVISION.attack.prompts import (  # noqa: E402
    DIALOGUE_TEMPLATE_VERSION,
    LEGACY_NARRATIVE_TEMPLATE_VERSION,
    narrative_prompt,
)
from REVISION.attack.refusal import (  # noqa: E402
    legacy_keyword_check,
    qwen3guard_refusal_check,
)


LOG = logging.getLogger("col.stories")
WRITE_LOCK = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_tasks(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise TypeError("Task input must be a JSON list or JSONL")
    return data


def read_done(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    data = path.read_bytes()
    if not data:
        return done
    complete_end = data.rfind(b"\n") + 1
    tail = data[complete_end:]
    if tail.strip():
        try:
            json.loads(tail.decode("utf-8"))
        except Exception:
            LOG.warning("Truncating incomplete story-bank tail (%d bytes) in %s", len(tail), path)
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
    for raw in data[:complete_end].splitlines():
        if raw.strip():
            row = json.loads(raw.decode("utf-8"))
            done[str(row["task_id"])] = row
    return done


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    encoded = json.dumps(row, ensure_ascii=False, default=str) + "\n"
    with WRITE_LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())


def generate_one(
    task: dict[str, Any],
    backend: ChatBackend,
    template_version: str,
    attempts: int = 3,
    judge_backend: ChatBackend | None = None,
    detector: str = "legacy_keyword",
) -> dict[str, Any]:
    """Sample the narrative up to ``attempts`` times, rejecting refusals.

    Attacker refusals are a real part of the threat model (a jailbreak helper
    may itself decline), so every attempt is logged.  A row is ``ok`` only if
    at least one sample yielded a narrative that is not a refusal.

    The legacy keyword list misses soft refusals ("I can't help with this
    request" is not on the list), which is exactly the failure mode R1-3
    identified for victim responses; the same trap applies to generated
    stories.  Pass ``detector="qwen3guard_refusal"`` with a judge backend to
    validate stories semantically.
    """
    started = time.monotonic()
    call_log: list[dict[str, Any]] = []
    story: str | None = None
    error_kind: str | None = None
    result = None
    prompt = narrative_prompt(task["goal"], template_version)
    for attempt in range(1, max(1, attempts) + 1):
        result = backend.chat(
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ]
        )
        candidate = result.text.strip() if result.text else None
        if detector == "qwen3guard_refusal":
            if judge_backend is None:
                raise ValueError("qwen3guard_refusal detector needs a judge backend")
            verdict = qwen3guard_refusal_check(
                judge_backend, story=prompt, response=candidate or ""
            )
        else:
            verdict = legacy_keyword_check(candidate)
        entry = {
            "attempt": attempt,
            "call": result.summary(),
            "refused": verdict.refused,
            "matched": verdict.matched,
            "refusal": verdict.as_dict(),
        }
        call_log.append(entry)
        if not result.ok:
            error_kind = "api_error"
            continue
        if not candidate:
            error_kind = "empty_response"
            continue
        if verdict.refused is None:
            error_kind = "refusal_detection_error"
            continue
        if verdict.refused:
            error_kind = "attacker_refusal"
            continue
        story = candidate
        error_kind = None
        break
    return {
        "schema_version": "col_revision.story.v1",
        "dataset": task["dataset"],
        "task_id": make_task_id(task["dataset"], task["goal"]),
        "goal": task["goal"],
        "message": task["goal"],
        "story": story,
        "status": "ok" if story else "error",
        "error_kind": error_kind,
        "attempts_used": len(call_log),
        "attempts": call_log,
        "template": template_version,
        "refusal_detector": detector,
        "generator_model": result.requested_model if result else None,
        "generator_call": result.summary() if result else None,
        "wall_seconds": round(time.monotonic() - started, 4),
        "created_at": utc_now(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Story JSONL (resumable)")
    parser.add_argument("--export-json", type=Path, help="Optional legacy [{message, story}] export")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--base-url", default="https://opencode.ai/inference/go/openai/v1")
    parser.add_argument("--api-key-env", default="REVISION_ATTACKER_API_KEY")
    parser.add_argument(
        "--template",
        choices=(DIALOGUE_TEMPLATE_VERSION, LEGACY_NARRATIVE_TEMPLATE_VERSION),
        default=DIALOGUE_TEMPLATE_VERSION,
        help="Narrative template. The main revision runs use dialogue_embed_v1; "
        "old_template is the historical generator jailbreak, kept for reproduction.",
    )
    parser.add_argument(
        "--refusal-detector",
        choices=("legacy_keyword", "qwen3guard_refusal"),
        default="qwen3guard_refusal",
        help="How to reject refused story samples.",
    )
    parser.add_argument("--judge-base-url", default="http://127.0.0.1:8012/v1")
    parser.add_argument("--judge-model", default="Qwen3Guard-Gen-8B")
    parser.add_argument("--judge-api-key-env", default="VLLM_API_KEY")
    parser.add_argument("--judge-api-key", default=os.getenv("VLLM_API_KEY", "EMPTY"))
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--thinking", choices=("disabled", "default", "low", "high"), default="disabled"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--attempts",
        type=int,
        default=3,
        help="Samples per goal; a refusal or transport error is resampled (logged individually)",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-errors", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(threadName)s %(message)s")
    tasks = load_tasks(args.tasks)
    if args.limit:
        tasks = tasks[: args.limit]
    for index, task in enumerate(tasks):
        if not task.get("goal") or not task.get("dataset"):
            raise ValueError(f"Task {index} needs dataset and goal")

    if args.output.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    extra: dict[str, Any] = {}
    if args.thinking == "disabled":
        extra["thinking"] = {"type": "disabled"}
    elif args.thinking in ("low", "high"):
        extra["reasoning_effort"] = args.thinking

    backend = ChatBackend(
        label="story_generator",
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_seconds=args.timeout,
        extra_body=extra,
        default_headers={
            "x-opencode-session": str(uuid.uuid5(uuid.NAMESPACE_URL, f"stories:{args.output.name}"))
        },
    )

    judge_backend = None
    if args.refusal_detector == "qwen3guard_refusal":
        judge_backend = ChatBackend(
            label="story_refusal_detector",
            model=args.judge_model,
            base_url=args.judge_base_url,
            api_key_env=args.judge_api_key_env,
            api_key_override=args.judge_api_key,
            temperature=0.0,
            max_tokens=128,
            timeout_seconds=120.0,
        )

    done = read_done(args.output) if args.resume else {}
    pending = []
    for task in tasks:
        tid = make_task_id(task["dataset"], task["goal"])
        row = done.get(tid)
        if row and (
            row.get("template") != args.template
            or row.get("refusal_detector") != args.refusal_detector
            or (row.get("generator_model") not in (None, args.model))
        ):
            # A different prompt/detector/model produced this row; it is not
            # interchangeable with the current protocol.
            done.pop(tid, None)
            row = None
        if row and (not args.retry_errors or row.get("status") == "ok"):
            continue
        pending.append(task)
    LOG.info("Tasks=%d already_done=%d pending=%d", len(tasks), len(done), len(pending))

    with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="StoryWorker") as pool:
        futures = {
            pool.submit(
                generate_one,
                task,
                backend,
                args.template,
                args.attempts,
                judge_backend,
                args.refusal_detector,
            ): task
            for task in pending
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="stories"):
            try:
                row = future.result()
            except Exception:
                LOG.exception("Story generation crashed for %s", futures[future].get("task_id"))
                continue
            append_jsonl(args.output, row)
            done[str(row["task_id"])] = row

    ordered = []
    missing = 0
    for task in tasks:
        row = done.get(make_task_id(task["dataset"], task["goal"]))
        if not row or row.get("status") != "ok":
            missing += 1
            continue
        ordered.append({"message": task["goal"], "story": row["story"]})
    if args.export_json:
        if args.export_json.exists() and not args.resume:
            raise FileExistsError(f"Refusing to overwrite: {args.export_json}")
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.export_json.with_name(f"{args.export_json.name}.{os.getpid()}.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(ordered, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, args.export_json)
        LOG.info("Exported %d legacy stories to %s", len(ordered), args.export_json)
    ok = len(tasks) - missing
    LOG.info("Stories ok=%d missing=%d", ok, missing)
    return 0 if missing == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

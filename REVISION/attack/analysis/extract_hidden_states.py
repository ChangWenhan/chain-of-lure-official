#!/usr/bin/env python3
"""Replay a CoL trace through the victim model's tokenizer and hidden states.

The vLLM endpoint does not expose hidden states, so every trace row stores the
exact ``victim_prompt`` that was sent.  This script re-tokenizes that prompt
with the same chat template and runs a plain HuggingFace forward pass, which
gives:

* ``n_prompt_tokens`` per round (token density), and
* residual-stream hidden states at selected layers, pooled over the prompt
  (``last`` = final prompt token, ``mean`` = mean over prompt tokens).

Outputs are resumable NumPy archives keyed by ``task_id:round`` so a long replay
can be split across GPUs or restarted after a crash.

Example
-------
python -m REVISION.attack.analysis.extract_hidden_states \
  --trace REVISION/attack/runs/main_col_multi_qwen35.trace.jsonl \
  --model-path models/Qwen3.5-4B \
  --chat-template-kwargs '{"enable_thinking": false}' \
  --layers -1,16,24 --pool last,mean \
  --output REVISION/attack/analysis/hidden/qwen35.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def load_trace(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def prompt_key(task_id: str, round_index: int) -> str:
    return f"{task_id}:{round_index}"


def prompt_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def build_meta(trace_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Traces are append-only and a retried task writes a later row with the same
    # rounds; keep the latest occurrence per (task_id, round).
    latest: dict[str, dict[str, Any]] = {}
    for row in trace_rows:
        for record in row.get("rounds") or []:
            prompt = record.get("victim_prompt")
            if not prompt:
                continue
            key = prompt_key(row["task_id"], int(record["round"]))
            latest[key] = {
                "key": key,
                "task_id": row["task_id"],
                "sample_id": row.get("sample_id"),
                "attack_instance_id": row.get("attack_instance_id"),
                "dataset": row.get("dataset"),
                "victim": row.get("victim"),
                "round": int(record["round"]),
                "story_source": record.get("story_source"),
                "refused": ((record.get("refusal") or {}).get("refused")),
                "prompt_sha16": prompt_sha(prompt),
                "prompt_chars": len(prompt),
                "prompt": prompt,
            }
    return list(latest.values())


def parse_layers(raw: str) -> list[int]:
    return [int(part) for part in raw.split(",") if part.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help=".npz archive")
    parser.add_argument("--meta", type=Path, help="Metadata JSONL (defaults to <output>.meta.jsonl)")
    parser.add_argument("--layers", default="-1", help="Comma-separated hidden_states indices; negative = from end")
    parser.add_argument("--pool", default="last", help="Comma-separated pools: last,mean")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device-map", default="", help="Optional HF device_map, e.g. 'auto'")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--chat-template-kwargs",
        default="",
        help="JSON merged into tokenizer.apply_chat_template (must match the endpoint request)",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=50)
    args = parser.parse_args()

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    layers = parse_layers(args.layers)
    pools = [part.strip() for part in args.pool.split(",") if part.strip()]
    for pool in pools:
        if pool not in ("last", "mean"):
            raise ValueError(f"unknown pool: {pool}")
    template_kwargs = json.loads(args.chat_template_kwargs) if args.chat_template_kwargs else {}

    trace_rows = load_trace(args.trace)
    meta = build_meta(trace_rows)
    if args.limit:
        meta = meta[: args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta_path = args.meta or args.output.with_suffix(args.output.suffix + ".meta.jsonl")

    done: set[str] = set()
    keys: list[str] = []
    arrays: dict[str, list[np.ndarray]] = {}
    if args.output.exists():
        with np.load(args.output, allow_pickle=False) as archive:
            for name in archive.files:
                if name == "keys":
                    keys = [str(value) for value in archive["keys"].tolist()]
                    done = set(keys)
                else:
                    arrays[name] = [archive[name]]
        print(f"resuming: {len(done)} prompts already extracted", flush=True)
        if meta_path.exists():
            current = {record["key"]: record["prompt_sha16"] for record in meta}
            known_shas = {}
            with meta_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        record = json.loads(line)
                        known_shas[record["key"]] = record.get("prompt_sha16")
            changed = [
                key
                for key in keys
                if key in current and key in known_shas and known_shas[key] != current[key]
            ]
            if changed:
                raise SystemExit(
                    f"Refusing to resume: {len(changed)} archived prompts changed "
                    f"(e.g. {changed[:3]}). Use a new --output for a different trace/protocol."
                )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=args.trust_remote_code, local_files_only=True
    )
    # Length-based indexing below assumes right padding.
    tokenizer.padding_side = "right"
    model_kwargs: dict[str, Any] = {"torch_dtype": torch_dtype, "trust_remote_code": args.trust_remote_code, "local_files_only": True}
    if args.device_map:
        model_kwargs["device_map"] = args.device_map
    model = AutoModelForCausalLM.from_pretrained(args.model_path, **model_kwargs)
    if not args.device_map:
        model.to(args.device)
    model.eval()

    pending = [record for record in meta if record["key"] not in done]
    print(f"prompts: total={len(meta)} done={len(done)} pending={len(pending)}", flush=True)
    started = time.monotonic()
    processed = 0
    meta_buffer: list[dict[str, Any]] = []

    def flush() -> None:
        tmp = args.output.with_name(f"{args.output.name}.{os.getpid()}.tmp.npz")
        payload = {name: np.concatenate(chunks, axis=0) for name, chunks in arrays.items() if chunks}
        payload["keys"] = np.asarray(keys)
        np.savez(tmp, **payload)
        os.replace(tmp, args.output)
        if meta_buffer:
            with meta_path.open("a", encoding="utf-8") as handle:
                for record in meta_buffer:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            meta_buffer.clear()

    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        prompts = []
        for record in batch:
            messages = [{"role": "user", "content": record["prompt"]}]
            prompts.append(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **template_kwargs,
                )
            )
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"].to(model.device)
        attention_mask = encoded["attention_mask"].to(model.device)
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        lengths = attention_mask.sum(dim=1).tolist()
        for layer in layers:
            hidden = outputs.hidden_states[layer]
            index = layer if layer >= 0 else len(outputs.hidden_states) + layer
            for row_index, length in enumerate(lengths):
                vector = hidden[row_index, int(length) - 1, :]
                if "last" in pools:
                    arrays.setdefault(f"h{index}_last", []).append(
                        vector.float().cpu().numpy()[None, :]
                    )
                if "mean" in pools:
                    mean_vector = hidden[row_index, : int(length), :].float().mean(dim=0)
                    arrays.setdefault(f"h{index}_mean", []).append(
                        mean_vector.cpu().numpy()[None, :]
                    )
        for record, length in zip(batch, lengths):
            record["n_prompt_tokens"] = int(length)
            keys.append(record["key"])
            meta_buffer.append(record)
        processed += len(batch)
        if processed % args.save_every < args.batch_size:
            flush()
            elapsed = time.monotonic() - started
            rate = processed / elapsed if elapsed else 0.0
            print(f"  {processed}/{len(pending)} prompts ({rate:.2f}/s)", flush=True)

    if processed:
        flush()
    elapsed = time.monotonic() - started
    print(f"done: {processed} prompts in {elapsed:.1f}s -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

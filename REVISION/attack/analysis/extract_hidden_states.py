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
  --trace REVISION/attack/runs/col_multi_main_dialogue-qwen35.trace.jsonl \
  --model-path /mnt/disk/cwh/LLMs/Qwen3.5-4B \
  --layers -1,16,24 --pool last,mean \
  --output REVISION/attack/analysis/hidden/qwen35.npz

The chat-template kwargs are read from ``<trace>.manifest.json`` so the replay
uses exactly the tokenization the endpoint used.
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


def kwargs_from_manifest(path: Path) -> dict[str, Any]:
    """Recover the tokenizer kwargs the victim endpoint actually used.

    vLLM receives them as ``extra_body.chat_template_kwargs``; HuggingFace's
    ``apply_chat_template`` takes the same keys as direct keyword arguments.
    Tokenizing with a different template (e.g. Qwen's thinking mode) produces
    different token counts and hidden states, so the manifest is authoritative.
    """
    manifest = json.loads(path.read_text(encoding="utf-8"))
    extra = (manifest.get("victim") or {}).get("extra_body") or {}
    kwargs = extra.get("chat_template_kwargs")
    return dict(kwargs) if isinstance(kwargs, dict) else {}


def repair_meta_tail(path: Path) -> None:
    """Drop a torn final line in place, without rewriting the valid prefix.

    ``write_bytes`` would truncate the file before writing the prefix back, so
    an interruption during repair could destroy metadata for vectors that are
    already archived.  ``r+b`` + ``truncate`` only changes the file length.
    """
    with path.open("r+b") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        if size == 0:
            return
        handle.seek(size - 1)
        if handle.read(1) == b"\n":
            return
        position = size
        cut = 0
        while position > 0:
            start = max(0, position - 65536)
            handle.seek(start)
            chunk = handle.read(position - start)
            index = chunk.rfind(b"\n")
            if index >= 0:
                cut = start + index + 1
                break
            position = start
        handle.truncate(cut)
        handle.flush()
        os.fsync(handle.fileno())


def find_manifest(trace: Path) -> Path | None:
    name = trace.name
    for suffix in (".trace.jsonl", ".trace.json"):
        if name.endswith(suffix):
            candidate = trace.with_name(name[: -len(suffix)] + ".manifest.json")
            return candidate if candidate.exists() else None
    return None


def glue_negative_values(argv: list[str]) -> list[str]:
    """Keep ``--layers -1,24`` from being read as an option.

    The documented example uses a space-separated value, but argparse treats
    any token starting with ``-`` as a flag.  Only --layers takes negative
    numbers, so join just that pair and leave everything else untouched.
    """
    out: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        value = argv[index + 1] if index + 1 < len(argv) else ""
        if token == "--layers" and value[:1] == "-" and all(
            char.isdigit() or char in ",-" for char in value
        ):
            out.append(f"--layers={value}")
            index += 2
            continue
        out.append(token)
        index += 1
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help=".npz archive")
    parser.add_argument("--meta", type=Path, help="Metadata JSONL (defaults to <output>.meta.jsonl)")
    parser.add_argument("--layers", default="-1", help="Comma-separated hidden_states indices; negative = from end")
    parser.add_argument("--pool", default="last", help="Comma-separated pools: last,mean")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--max-length",
        type=int,
        default=0,
        help="0 = no truncation (default). A positive value bounds the prompt; "
        "prompts longer than it are an error unless --on-too-long truncate.",
    )
    parser.add_argument("--on-too-long", choices=("error", "truncate"), default="error")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device-map", default="", help="Optional HF device_map, e.g. 'auto'")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Run manifest holding the endpoint's chat_template_kwargs "
        "(default: <trace>.manifest.json if present)",
    )
    parser.add_argument(
        "--chat-template-kwargs",
        default=None,
        help="JSON merged into tokenizer.apply_chat_template (must match the endpoint request); "
        "defaults to the run manifest's chat_template_kwargs",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument(
        "--allow-legacy-archive",
        action="store_true",
        help="Resume a headerless npz after manually confirming its extraction settings",
    )
    args = parser.parse_args(glue_negative_values(sys.argv[1:]))

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    layers = parse_layers(args.layers)
    pools = [part.strip() for part in args.pool.split(",") if part.strip()]
    for pool in pools:
        if pool not in ("last", "mean"):
            raise ValueError(f"unknown pool: {pool}")

    manifest_path = args.manifest or find_manifest(args.trace)
    manifest_kwargs = kwargs_from_manifest(manifest_path) if manifest_path else {}
    if args.chat_template_kwargs is not None:
        template_kwargs = json.loads(args.chat_template_kwargs)
        if manifest_path and template_kwargs != manifest_kwargs:
            raise SystemExit(
                f"--chat-template-kwargs {template_kwargs} disagree with the run manifest's "
                f"{manifest_kwargs}; tokenization must match the endpoint"
            )
    elif manifest_path:
        template_kwargs = manifest_kwargs
        print(f"chat template kwargs from {manifest_path}: {template_kwargs}", flush=True)
    else:
        template_kwargs = {}
        print(
            "WARNING: no run manifest found; tokenizing with the tokenizer default template",
            flush=True,
        )

    trace_rows = load_trace(args.trace)
    meta = build_meta(trace_rows)
    if args.limit:
        meta = meta[: args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta_path = args.meta or args.output.with_suffix(args.output.suffix + ".meta.jsonl")
    # A process killed during an append can leave a torn final line.  Drop it
    # before anything parses the file; every complete record ends in a newline.
    if meta_path.exists():
        repair_meta_tail(meta_path)

    header = {
        "schema": 2,
        "model_path": str(args.model_path.resolve()),
        "chat_template_kwargs": template_kwargs,
        "add_generation_prompt": True,
        "layers": layers,
        "pools": pools,
        "dtype": args.dtype,
        "max_length": args.max_length,
        "on_too_long": args.on_too_long,
    }
    header_json = json.dumps(header, sort_keys=True)

    done: set[str] = set()
    keys: list[str] = []
    arrays: dict[str, list[np.ndarray]] = {}
    if args.output.exists():
        with np.load(args.output, allow_pickle=False) as archive:
            if "header" in archive.files:
                stored = str(archive["header"].item())
                if stored != header_json:
                    raise SystemExit(
                        "Refusing to resume: this archive was built with different tokenization "
                        f"or extraction settings.\n  stored: {stored}\n  now:    {header_json}"
                    )
            elif not args.allow_legacy_archive:
                raise SystemExit(
                    "Refusing to resume: this archive has no header, so its tokenization and "
                    "truncation settings cannot be verified.  Re-extract it, or pass "
                    "--allow-legacy-archive if you have confirmed they match."
                )
            for name in archive.files:
                if name == "keys":
                    keys = [str(value) for value in archive["keys"].tolist()]
                    done = set(keys)
                elif name == "header":
                    continue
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
    if tokenizer.pad_token is None:
        # Decoder-only tokenizers (e.g. Llama-3) have no pad token.  With right
        # padding plus an attention mask the pad id never enters a pooled
        # vector, and the per-prompt token count is exact either way.
        tokenizer.pad_token = tokenizer.eos_token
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
        # Record the prompt hashes *before* the archive that contains the keys:
        # a crash in between then leaves harmless extra metadata instead of
        # archived keys with no prompt hash (which the probe refuses to join).
        if meta_buffer:
            with meta_path.open("a", encoding="utf-8") as handle:
                for record in meta_buffer:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            meta_buffer.clear()
        tmp = args.output.with_name(f"{args.output.name}.{os.getpid()}.tmp.npz")
        payload = {name: np.concatenate(chunks, axis=0) for name, chunks in arrays.items() if chunks}
        payload["keys"] = np.asarray(keys)
        payload["header"] = np.asarray(header_json)
        np.savez(tmp, **payload)
        os.replace(tmp, args.output)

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
            truncation=False,
            add_special_tokens=False,
        )
        true_lengths = encoded["attention_mask"].sum(dim=1).tolist()
        truncated_batch = False
        if args.max_length and max(true_lengths) > args.max_length:
            if args.on_too_long == "error":
                raise SystemExit(
                    f"prompt length {max(true_lengths)} exceeds --max-length {args.max_length}; "
                    "n_prompt_tokens would be censored. Raise the limit or pass "
                    "--on-too-long truncate to record the truncation explicitly."
                )
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
                add_special_tokens=False,
            )
            truncated_batch = True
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
            record["prompt_truncated"] = truncated_batch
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

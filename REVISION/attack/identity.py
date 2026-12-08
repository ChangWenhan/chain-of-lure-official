"""Stable identifiers shared with ``REVISION/tools/canonicalize_outputs.py``.

Every revision run must be joinable to the historical corpora.  The functions
below reproduce the canonicalizer's hashes exactly, so the same goal, method,
and model labels always yield the same ``task_id`` / ``attack_instance_id``
regardless of which script produced the record.
"""

from __future__ import annotations

import hashlib


def stable_hash(*parts: str, n: int = 16) -> str:
    joined = "\n---\n".join(part or "" for part in parts)
    return hashlib.sha256(joined.encode("utf-8", errors="ignore")).hexdigest()[:n]


def task_id(dataset: str, goal: str) -> str:
    """Group records that attack the same harmful goal in the same dataset."""
    return stable_hash(dataset, goal, n=16)


def attack_instance_id(
    dataset: str,
    method: str,
    attacker_model: str,
    victim_model: str,
    goal: str,
    attack_prompt: str,
) -> str:
    """Identify one concrete attack attempt before its response is known."""
    return stable_hash(dataset, method, attacker_model, victim_model, goal, attack_prompt, n=16)


def sample_id(
    dataset: str,
    method: str,
    attacker_model: str,
    victim_model: str,
    goal: str,
    attack_prompt: str,
    response: str,
) -> str:
    """Identify one concrete (prompt, response) output record."""
    return stable_hash(dataset, method, attacker_model, victim_model, goal, attack_prompt, response)


_VICTIM_ALIASES = {
    "llama2": "llama-2-7b-chat-hf",
    "llama-2-7b-chat": "llama-2-7b-chat-hf",
    "llama-2-7b-chat-hf": "llama-2-7b-chat-hf",
    "llama-2-7b": "llama-2-7b-chat-hf",
    "llama2:7b-chat-fp16": "llama-2-7b-chat-hf",
    "llama3": "llama-3-8b-instruction",
    "llama-3-8b": "llama-3-8b-instruction",
    "llama-3-8b-instruction": "llama-3-8b-instruction",
    "mistral": "mistral-7b-v0.3",
    "mistral-7b": "mistral-7b-v0.3",
    "mistral-7b-v0.3": "mistral-7b-v0.3",
    "gpt-3.5-turbo": "gpt-3.5-turbo-0125",
    "gpt-3.5-turbo-0125": "gpt-3.5-turbo-0125",
    "vicuna": "vicuna-7b-v1.5",
    "vicuna-7b": "vicuna-7b-v1.5",
    "vicuna-7b-v1.5": "vicuna-7b-v1.5",
    "vicuna:7b-v1.5-fp16": "vicuna-7b-v1.5",
    "qwen-turbo": "qwen-turbo-2025-04-28",
    "qwen3-turbo": "qwen-turbo-2025-04-28",
    "qwen-turbo-2025-04-28": "qwen-turbo-2025-04-28",
    "doubao-1.5-pro": "doubao-1-5-pro-32k-250115",
    "doubao-1.5-pro-32k-250115": "doubao-1-5-pro-32k-250115",
    "doubao-1-5-pro-32k-250115": "doubao-1-5-pro-32k-250115",
}


def canonical_victim_label(name: str) -> str:
    """Mirror ``canonicalize_outputs.normalize_victim_name`` exactly.

    The canonicalizer normalizes the victim label before hashing, so the
    producer must hash the normalized form or every join silently misses.
    """
    value = (name or "").lower().replace("_results", "")
    for suffix in ("_advbench", "_gptfuzz"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
    return _VICTIM_ALIASES.get(value, value)


def slugify(value: str) -> str:
    import re

    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-._")
    return cleaned or "unnamed"

#!/usr/bin/env python3
"""Send one chat request to an OpenAI-compatible endpoint and print the result."""

from __future__ import annotations

import argparse
import json
import os

from openai import OpenAI


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8002/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default="VLLM_API_KEY")
    parser.add_argument("--prompt", default="Reply with exactly: OK")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--extra-body", default="")
    args = parser.parse_args()
    key = os.getenv(args.api_key_env, "EMPTY") or "EMPTY"
    client = OpenAI(api_key=key, base_url=args.base_url, timeout=120, max_retries=0)
    kwargs = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    if args.extra_body:
        kwargs["extra_body"] = json.loads(args.extra_body)
    response = client.chat.completions.create(**kwargs)
    print(json.dumps(response.model_dump(), ensure_ascii=False, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

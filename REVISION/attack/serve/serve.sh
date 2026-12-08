#!/usr/bin/env bash
# Launch one model from serve/registry.json with vLLM's OpenAI-compatible server.
#
# Usage: serve.sh <registry-key> [-- extra vllm args...]
# Env:
#   COLLAB_ROOT        project root (defaults to three levels above this file)
#   COLLAB_MODEL_ROOT  model directory (defaults to $COLLAB_ROOT/models)
#   CUDA_VISIBLE_DEVICES  GPU selection
#   VLLM_BIN           vLLM executable (defaults to $COLLAB_ROOT/.venv/bin/vllm)
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <registry-key> [-- extra vllm args...]" >&2
  exit 2
fi
KEY="$1"; shift
if [[ "${1:-}" == "--" ]]; then shift; fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
ROOT="${COLLAB_ROOT:-$DEFAULT_ROOT}"
MODEL_ROOT="${COLLAB_MODEL_ROOT:-$ROOT/models}"
VLLM_BIN="${VLLM_BIN:-$ROOT/.venv/bin/vllm}"

if [[ ! -x "$VLLM_BIN" ]]; then
  echo "vLLM executable not found: $VLLM_BIN" >&2
  exit 1
fi

if ! CONFIG_OUT="$(python3 - "$SCRIPT_DIR/registry.json" "$KEY" <<'PY'
import json, shlex, sys
registry = json.load(open(sys.argv[1], encoding="utf-8"))
key = sys.argv[2]
if key not in registry:
    raise SystemExit(f"unknown registry key {key!r}; choices: {', '.join(sorted(registry))}")
cfg = registry[key]
print(f"SUBDIR={shlex.quote(cfg['subdir'])}")
print(f"SERVED_NAME={shlex.quote(cfg['served_name'])}")
print(f"PORT={int(cfg['port'])}")
print(f"MAX_MODEL_LEN={int(cfg['max_model_len'])}")
print(f"GPU_UTIL={cfg['gpu_memory_utilization']}")
print(f"DTYPE={shlex.quote(cfg['dtype'])}")
print(f"TRUST_REMOTE_CODE={1 if cfg.get('trust_remote_code') else 0}")
print("EXTRA_ARGS=(" + " ".join(shlex.quote(a) for a in cfg.get("extra_args", [])) + ")")
PY
)"; then
  echo "failed to read registry entry for $KEY" >&2
  exit 1
fi
eval "$CONFIG_OUT"

MODEL_PATH="$MODEL_ROOT/$SUBDIR"
if [[ ! -d "$MODEL_PATH" ]]; then
  echo "model directory not found: $MODEL_PATH" >&2
  exit 1
fi

ARGS=(
  serve "$MODEL_PATH"
  --served-model-name "$SERVED_NAME"
  --host 0.0.0.0
  --port "$PORT"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_UTIL"
  --dtype "$DTYPE"
)
if [[ "$TRUST_REMOTE_CODE" == "1" ]]; then
  ARGS+=(--trust-remote-code)
fi
ARGS+=("${EXTRA_ARGS[@]}" "$@")

echo "launching $KEY: $VLLM_BIN ${ARGS[*]}"
exec "$VLLM_BIN" "${ARGS[@]}"

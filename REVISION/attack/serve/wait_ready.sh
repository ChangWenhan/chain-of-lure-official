#!/usr/bin/env bash
# Wait until an OpenAI-compatible vLLM endpoint answers /v1/models.
# Usage: wait_ready.sh <port> [timeout_seconds] [host]
set -euo pipefail
PORT="${1:?port required}"
TIMEOUT="${2:-900}"
HOST="${3:-127.0.0.1}"
DEADLINE=$((SECONDS + TIMEOUT))
while (( SECONDS < DEADLINE )); do
  if curl -fsS -m 3 "http://$HOST:$PORT/v1/models" >/dev/null 2>&1; then
    echo "ready: http://$HOST:$PORT/v1"
    exit 0
  fi
  sleep 3
done
echo "timeout waiting for http://$HOST:$PORT/v1" >&2
exit 1

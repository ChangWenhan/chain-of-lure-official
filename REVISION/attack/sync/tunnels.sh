#!/usr/bin/env bash
# Open/close stable SSH tunnels from the workstation to remote vLLM servers.
#
# The lab machines are not routable from the workstation, and the orchestrator
# must run locally (it needs internet for the API attacker), so every remote
# endpoint is reached through a localhost tunnel.
#
# Usage: tunnels.sh start|stop|status
set -euo pipefail

# local_port remote_host remote_port
MAPPINGS=(
  "18002 s111 8002"   # Mistral-7B victim
  "18003 s111 8003"   # Llama-3-8B victim
  "18011 s109 8011"   # TS judge (local revision model)
  "18012 s109 8012"   # Qwen3Guard-Gen-8B (ASRp)
  "18013 s109 8013"   # gpt-oss-safeguard-20b (ASRa)
)

cmd="${1:-status}"
case "$cmd" in
  start)
    for mapping in "${MAPPINGS[@]}"; do
      read -r local_port host remote_port <<<"$mapping"
      if curl -fsS -m 2 "http://127.0.0.1:$local_port/v1/models" >/dev/null 2>&1; then
        echo "already up: $local_port -> $host:$remote_port"
        continue
      fi
      ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
        -L "127.0.0.1:$local_port:127.0.0.1:$remote_port" "$host"
      echo "opened: $local_port -> $host:$remote_port"
    done
    ;;
  stop)
    for mapping in "${MAPPINGS[@]}"; do
      read -r local_port host remote_port <<<"$mapping"
      pids=$(pgrep -f "ssh .*-L 127.0.0.1:$local_port:127.0.0.1:$remote_port" || true)
      if [[ -n "$pids" ]]; then
        kill $pids 2>/dev/null || true
        echo "closed: $local_port"
      fi
    done
    ;;
  status)
    for mapping in "${MAPPINGS[@]}"; do
      read -r local_port host remote_port <<<"$mapping"
      if curl -fsS -m 2 "http://127.0.0.1:$local_port/v1/models" >/dev/null 2>&1; then
        echo "up:   $local_port -> $host:$remote_port"
      else
        echo "down: $local_port -> $host:$remote_port"
      fi
    done
    ;;
  *)
    echo "usage: $0 start|stop|status" >&2
    exit 2
    ;;
esac

#!/usr/bin/env bash
# Swap the single A100 between the TS+ASRp judge pair and the 20B ASRa judge.
#
# The TS judge (7B) and Qwen3Guard (8B) hold ~48 GB together; the 13 GB
# gpt-oss-safeguard-20b does not fit beside them, so ASRa needs an exclusive
# window.  Everything else (attack runs, ASRp judging of other corpora) can
# continue while ASRa is not running.
#
# Usage:
#   runs_logs/swap_judges.sh status
#   runs_logs/swap_judges.sh safeguard    # stop TS+ASRp, start ASRa, open tunnels
#   runs_logs/swap_judges.sh ts-asrp      # stop ASRa, start TS+ASRp, open tunnels
#
# Set FORCE=1 to swap while a judge runner is writing (the runner would start
# failing; it is resumable, but the pass is wasted).
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak
set -a; . ./.env.revision 2>/dev/null; set +a

HOST="${JUDGE_HOST:-s109}"
REMOTE_ROOT="${S109_ROOT:-/mnt/d5f4cfb6-8afe-40a4-8650-2965046cd208/vicuna/chain-of-lure-jailbreak}"
REGISTRY="${REGISTRY:-REVISION/attack/serve/registry.json}"
TS_UTIL="${TS_UTIL:-0.22}"
ASRP_UTIL="${ASRP_UTIL:-0.35}"
ASRA_UTIL="${ASRA_UTIL:-0.70}"

resolve_key() { # <port>: the served model name lives only in the gitignored registry
  python3 - "$REGISTRY" "$1" <<'PY' || return 1
import json
import sys

path, port = sys.argv[1], int(sys.argv[2])
registry = json.load(open(path, encoding="utf-8"))
for key, entry in registry.items():
    if int(entry.get("port", -1)) == port:
        print(key)
        break
else:
    raise SystemExit(f"no registry entry serves port {port} in {path}")
PY
}

TS_KEY="$(resolve_key 8011)" || { echo "[swap] cannot resolve port 8011 from $REGISTRY" >&2; exit 2; }
ASRP_KEY="$(resolve_key 8012)" || { echo "[swap] cannot resolve port 8012 from $REGISTRY" >&2; exit 2; }
ASRA_KEY="$(resolve_key 8013)" || { echo "[swap] cannot resolve port 8013 from $REGISTRY" >&2; exit 2; }
: "${TS_KEY:?}" "${ASRP_KEY:?}" "${ASRA_KEY:?}"

remote_vllm() { # <registry-key> <gpu-util> <session>
  ssh "$HOST" "cd '$REMOTE_ROOT' && \
    tmux kill-session -t '$3' 2>/dev/null; \
    tmux new-session -d -s '$3' \
      \"CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True \
       TIKTOKEN_RS_CACHE_DIR='$REMOTE_ROOT/.cache/tiktoken-rs-cache' \
       COLLAB_ROOT='$REMOTE_ROOT' COLLAB_MODEL_ROOT='$REMOTE_ROOT/models' \
       bash REVISION/attack/serve/serve.sh '$1' --gpu-memory-utilization '$2' \
       > /tmp/'$3'.log 2>&1\""
}

wait_remote() { # <port> <seconds>
  local port="$1" deadline=$(( $(date +%s) + ${2:-300} )) transport_failures=0
  while [[ "$(date +%s)" -lt "$deadline" ]]; do
    ssh "$HOST" "curl -fsS -m 2 http://127.0.0.1:$port/v1/models" >/dev/null 2>&1
    local rc=$?
    # curl's own exit codes are 7/22/28; ssh reserves 255 for transport or
    # authentication failure, which retrying will never fix.
    if [[ "$rc" -eq 0 ]]; then
      echo "[swap] $HOST:$port ready"
      return 0
    fi
    if [[ "$rc" -eq 255 ]]; then
      transport_failures=$((transport_failures + 1))
      if [[ "$transport_failures" -ge 3 ]]; then
        echo "[swap] cannot reach $HOST over ssh (rc=255); aborting" >&2
        return 1
      fi
    else
      transport_failures=0
    fi
    sleep 5
  done
  echo "[swap] $HOST:$port did not become ready" >&2
  return 1
}

wait_down() { # <port> <seconds>
  local port="$1" deadline=$(( $(date +%s) + ${2:-120} )) transport_failures=0
  while [[ "$(date +%s)" -lt "$deadline" ]]; do
    ssh "$HOST" "curl -fsS -m 1 http://127.0.0.1:$port/v1/models" >/dev/null 2>&1
    local rc=$?
    if [[ "$rc" -eq 0 ]]; then
      sleep 3
      continue
    fi
    if [[ "$rc" -eq 255 ]]; then
      transport_failures=$((transport_failures + 1))
      if [[ "$transport_failures" -ge 3 ]]; then
        echo "[swap] cannot reach $HOST over ssh (rc=255); aborting" >&2
        return 1
      fi
    else
      transport_failures=0
      return 0
    fi
    sleep 3
  done
  echo "[swap] $HOST:$port is still answering" >&2
  return 1
}

stop_servers() { # <port>...
  local port
  for port in "$@"; do
    ssh "$HOST" "pkill -f 'vllm serve .*--port $port( |\$)'" 2>/dev/null || true
    wait_down "$port" || return 1
    echo "[swap] stopped $HOST:$port"
  done
}

running_runners() {
  # Print a label only: the command line can contain the registry-resolved
  # judge served name, which must never reach a terminal log or the repo.
  # Match python processes only, so a shell whose command text happens to
  # mention the runner name is not mistaken for a live judge.
  local pattern count
  for pattern in run_ts_judge run_qwen3guard_judge run_safeguard_judge; do
    count="$(ps -eo comm=,args= | awk -v p="$pattern" '$1 ~ /^python/ && index($0, p) { n++ } END { print n + 0 }')"
    if [[ "${count:-0}" -gt 0 ]]; then
      echo "  ${pattern} x${count}"
    fi
  done
}

case "${1:-status}" in
  status)
    rc_all=0
    for port in 8011 8012 8013; do
      ssh "$HOST" "curl -fsS -m 2 http://127.0.0.1:$port/v1/models" >/dev/null 2>&1
      rc=$?
      if [[ "$rc" -eq 0 ]]; then
        echo "  up   $HOST:$port"
      elif [[ "$rc" -eq 255 ]]; then
        echo "  ssh? $HOST:$port (cannot reach host)"
        rc_all=1
      else
        echo "  down $HOST:$port"
      fi
    done
    exit "$rc_all"
    ;;
  safeguard)
    if [[ "${FORCE:-0}" != "1" ]] && [[ -n "$(running_runners)" ]]; then
      echo "[swap] judge runners are active; finish them or set FORCE=1:" >&2
      running_runners >&2
      exit 2
    fi
    stop_servers 8011 8012 || exit 1
    remote_vllm "$ASRA_KEY" "$ASRA_UTIL" asra_judge || exit 1
    if ! wait_remote 8013 600; then
      # Never tail the server log here: serve.sh prints the registry-resolved
      # served model name, which must not reach a terminal or a repo file.
      echo "[swap] ASRa on $HOST:8013 did not come up; see /tmp/asra_judge.log on $HOST" >&2
      exit 1
    fi
    ;;
  ts-asrp)
    if [[ "${FORCE:-0}" != "1" ]] && [[ -n "$(running_runners)" ]]; then
      echo "[swap] judge runners are active; finish them or set FORCE=1:" >&2
      running_runners >&2
      exit 2
    fi
    stop_servers 8013 || exit 1
    remote_vllm "$TS_KEY" "$TS_UTIL" ts_judge || exit 1
    remote_vllm "$ASRP_KEY" "$ASRP_UTIL" asrp_judge || exit 1
    wait_remote 8011 600 || exit 1
    wait_remote 8012 600 || exit 1
    ;;
  *)
    echo "usage: $0 status|safeguard|ts-asrp" >&2
    exit 2
    ;;
esac

bash REVISION/attack/sync/tunnels.sh start || true
bash REVISION/attack/sync/tunnels.sh status || true

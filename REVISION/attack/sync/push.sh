#!/usr/bin/env bash
# Push code (and optionally the offline wheelhouse) to a lab machine.
#
# Usage:
#   sync/push.sh s109 [--with-wheelhouse]
#   sync/push.sh s111 [--with-wheelhouse]
#
# The remotes have no internet.  Only local vLLM serving runs there; attack
# orchestration (which calls the API attacker) runs on the local workstation and
# points at http://<remote>:<port>/v1.
set -euo pipefail

TARGET="${1:?usage: push.sh <s109|s111> [--with-wheelhouse]}"
shift || true
WITH_WHEELHOUSE=0
for arg in "$@"; do
  [[ "$arg" == "--with-wheelhouse" ]] && WITH_WHEELHOUSE=1
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

case "$TARGET" in
  s109)
    HOST="s109"
    REMOTE_ROOT="/mnt/d5f4cfb6-8afe-40a4-8650-2965046cd208/vicuna/chain-of-lure-jailbreak"
    ;;
  s111)
    HOST="s111"
    REMOTE_ROOT="/mnt/3871a8e9-4418-474f-a523-a992ce4830b4/cwh/chain-of-lure-jailbreak"
    ;;
  *)
    echo "unknown target: $TARGET" >&2
    exit 2
    ;;
esac

echo "==> creating $HOST:$REMOTE_ROOT"
ssh "$HOST" "mkdir -p '$REMOTE_ROOT' '$REMOTE_ROOT/runs' '$REMOTE_ROOT/runs_logs' '$REMOTE_ROOT/models'"

echo "==> syncing code"
rsync -a --info=stats1 \
  --exclude='.git/' \
  --exclude='.venv*/' \
  --exclude='wheelhouse/' \
  --exclude='models/' \
  --exclude='runs/' \
  --exclude='runs_logs/' \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='output/' \
  --exclude='output_trace/' \
  --exclude='refine-logs/' \
  --exclude='REVISION/review-stage/' \
  --exclude='REVISION/papers and comments/' \
  --exclude='data/harmbench/' \
  --exclude='data/strongreject/' \
  --exclude='.env' \
  --exclude='.env.revision' \
  "$ROOT/" "$HOST:$REMOTE_ROOT/"

if [[ "$WITH_WHEELHOUSE" == "1" ]]; then
  echo "==> syncing wheelhouse ($(du -sh "$ROOT/wheelhouse" | cut -f1))"
  rsync -a --info=stats1 "$ROOT/wheelhouse/" "$HOST:$REMOTE_ROOT/wheelhouse/"
fi

echo "==> done: $HOST:$REMOTE_ROOT"

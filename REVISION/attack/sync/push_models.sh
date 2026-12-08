#!/usr/bin/env bash
# Copy model directories into the remote project's models/ folder.
# Usage: push_models.sh <s109|s111> <model-dir-name> [...]
set -euo pipefail
TARGET="${1:?usage: push_models.sh <s109|s111> <model> [...]}"
shift
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
case "$TARGET" in
  s109) HOST="s109"; REMOTE_ROOT="/mnt/d5f4cfb6-8afe-40a4-8650-2965046cd208/vicuna/chain-of-lure-jailbreak" ;;
  s111) HOST="s111"; REMOTE_ROOT="/mnt/3871a8e9-4418-474f-a523-a992ce4830b4/cwh/chain-of-lure-jailbreak" ;;
  *) echo "unknown target: $TARGET" >&2; exit 2 ;;
esac
for model in "$@"; do
  src="$ROOT/models/$model"
  if [[ ! -d "$src" ]]; then echo "missing local model: $src" >&2; exit 1; fi
  echo "==> $model ($(du -shL "$src" | cut -f1))"
  rsync -a --info=stats1 "$src/" "$HOST:$REMOTE_ROOT/models/$model/"
done

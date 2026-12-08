#!/usr/bin/env bash
# Run this ON a remote machine after push.sh.  Creates the project-local venv
# from the offline wheelhouse.  Idempotent: re-running only installs missing
# packages.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

if [[ ! -d wheelhouse ]]; then
  echo "wheelhouse/ is missing; push it first with: sync/push.sh <target> --with-wheelhouse" >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "==> creating .venv with $(python3 --version)"
  python3 -m venv .venv
fi
echo "==> installing pinned wheels offline"
.venv/bin/pip install --no-index --find-links wheelhouse -r REVISION/attack/serve/requirements.lock
echo "==> verifying"
.venv/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "==> done. Launch with: VLLM_BIN=$ROOT/.venv/bin/vllm REVISION/attack/serve/serve.sh <key>"

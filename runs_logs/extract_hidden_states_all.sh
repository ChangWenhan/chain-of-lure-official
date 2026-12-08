#!/usr/bin/env bash
# Replay finished CoL traces through each open-weight victim to archive
# per-round prompt token counts and residual-stream hidden states.
#
# The API victim (deepseek) has no local weights, so it is skipped: its trace
# still carries prompt/response text for the text-side mechanism analysis.
#
# The replay must use the same chat template the endpoint used, so the run
# manifest next to each trace is authoritative; the script always passes it.
#
# The victim vLLM servers hold most of each GPU, so stop them first (or set
# ALLOW_BUSY=1 to override the free-memory guard).
#
# Usage:
#   runs_logs/extract_hidden_states_all.sh                # qwen35 mistral llama
#   runs_logs/extract_hidden_states_all.sh qwen35
#   LAYERS=-1,16,24 POOL=last,mean RUN=qwen35 trace ...
set -uo pipefail
cd /mnt/disk/cwh/chain-of-lure-jailbreak

LAYERS="${LAYERS:--1,16,24}"
POOL="${POOL:-last,mean}"
BATCH="${BATCH:-4}"
OUT_DIR="${OUT_DIR:-REVISION/attack/analysis/hidden}"
S111_ROOT="${S111_ROOT:-/mnt/3871a8e9-4418-474f-a523-a992ce4830b4/cwh/chain-of-lure-jailbreak}"
ALLOW_BUSY="${ALLOW_BUSY:-0}"
VICTIMS=("$@")
if [[ ${#VICTIMS[@]} -eq 0 ]]; then VICTIMS=(qwen35 mistral llama); fi

local_model() {
  case "$1" in
    qwen35)  echo /mnt/disk/cwh/LLMs/Qwen3.5-4B ;;
    *)       echo "" ;;
  esac
}

remote_model() {
  case "$1" in
    mistral) echo models/mistral-7b-v0.3 ;;
    llama)   echo models/Llama-3-8b-instruction ;;
    *)       echo "" ;;
  esac
}

min_free_mib() {
  # 4B/7B/8B in bf16 plus activations for a small batch.
  case "$1" in
    qwen35) echo 12000 ;;
    *)      echo 20000 ;;
  esac
}

run_local() { # <victim> <trace> <model> <output>
  local victim="$1" trace="$2" model="$3" output="$4"
  local free gpu
  gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | sort -t, -k2 -n | tail -1 | cut -d, -f1 | tr -d ' ')"
  gpu="${CUDA_DEVICE:-$gpu}"
  free="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sort -n | tail -1)"
  if [[ "$ALLOW_BUSY" != "1" && "$free" -lt "$(min_free_mib "$victim")" ]]; then
    echo "[hidden] $victim: only ${free} MiB free; stop its vLLM server first" >&2
    return 3
  fi
  CUDA_VISIBLE_DEVICES="$gpu" .venv-col/bin/python -m REVISION.attack.analysis.extract_hidden_states \
    --trace "$trace" --model-path "$model" \
    --layers="$LAYERS" --pool "$POOL" --batch-size "$BATCH" \
    --output "$output"
}

run_remote() { # <victim> <trace> <model-rel> <output-rel>
  local victim="$1" trace="$2" model="$3" output="$4"
  local staging="tmp/hidden-$victim" gpu_sel="${CUDA_DEVICE:-}"
  ssh s111 "mkdir -p '$S111_ROOT/$staging' '$S111_ROOT/$(dirname "$output")'" || return 1
  rsync -a "$trace" "${trace%.trace.jsonl}.manifest.json" "s111:$S111_ROOT/$staging/" || return 1
  ssh s111 "cd '$S111_ROOT' && \
    gpu='$gpu_sel'; \
    if [[ -z \"\$gpu\" ]]; then gpu=\$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n | tail -1 | cut -d, -f1 | tr -d ' '); fi; \
    free=\$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' | awk -F, -v g=\"\$gpu\" '\$1==g{print \$2}'); \
    if [[ '$ALLOW_BUSY' != 1 && \$free -lt $(min_free_mib "$victim") ]]; then \
      echo \"[hidden] $victim: only \${free} MiB free on s111; stop its server first\" >&2; exit 3; fi && \
    echo \"[hidden] $victim on s111 gpu \$gpu\" && \
    CUDA_VISIBLE_DEVICES=\$gpu .venv/bin/python -m REVISION.attack.analysis.extract_hidden_states \
      --trace '$staging/$(basename "$trace")' --model-path '$model' \
      --layers='$LAYERS' --pool '$POOL' --batch-size '$BATCH' \
      --output '$output'" || return 1
  rsync -a "s111:$S111_ROOT/$output" "$output" || return 1
  rsync -a "s111:$S111_ROOT/$output.meta.jsonl" "$output.meta.jsonl" || return 1
}

status=0
for victim in "${VICTIMS[@]}"; do
  run="${RUN:-col_multi_main_dialogue}"
  # The probe trains on direct-question prompts and tests on story prompts, so
  # each run keeps its own archive instead of overwriting the other.
  case "$run" in
    col_multi_main_dialogue) tag="" ;;
    col_single_direct)       tag="_direct" ;;
    col_single_length_control) tag="_length" ;;
    *)                       tag="_${run#col_}" ;;
  esac
  tag="${TAG-$tag}"
  trace="REVISION/attack/runs/${run}-${victim}.trace.jsonl"
  if [[ ! -s "$trace" ]]; then
    echo "[hidden] skip $victim (no trace $trace)" >&2
    continue
  fi
  mkdir -p "$OUT_DIR"
  output="$OUT_DIR/${victim}${tag}.npz"
  model="$(local_model "$victim")"
  if [[ -n "$model" ]]; then
    echo "[hidden] $(date '+%F %T') local $victim"
    run_local "$victim" "$trace" "$model" "$output" || status=1
    continue
  fi
  remote_model="$(remote_model "$victim")"
  if [[ -z "$remote_model" ]]; then
    echo "[hidden] skip $victim (no local weights: API victim)" >&2
    continue
  fi
  echo "[hidden] $(date '+%F %T') s111 $victim"
  run_remote "$victim" "$trace" "$remote_model" "$output" || status=1
done

echo "[hidden] done (status=$status)"
exit "$status"

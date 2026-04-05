#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# SO101 "Put Yellow on Green" Training Script
# Uses the Evo-1 two-stage training pipeline:
#   Stage 1: Finetune action head only (VLM frozen)
#   Stage 2: Finetune both VLM + action head (full adaptation)
#
# Usage:
#   ./train_so101.sh [all|stage1|stage2|resume|validate]
#   Defaults to "all" (stage1 + stage2).
#
# Key environment overrides:
#   NUM_PROCESSES=4       # Number of GPUs
#   BATCH_SIZE=8          # Stage1 batch size
#   STAGE1_STEPS=5000     # Stage1 training steps
#   STAGE2_STEPS=20000    # Stage2 training steps
#   RUN_ROOT=/path/runs   # Output directory for checkpoints & logs
# ============================================================

MODE="${1:-all}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$SCRIPT_DIR/Evo_1"
DATASET_TEMPLATE_CONFIG="${REPO_DIR}/dataset/config_so101_put_yellow_on_green.yaml"

if [[ -z "${DATASET_BASE:-}" ]]; then
  for candidate in \
    "$SCRIPT_DIR/Dataset/put_yellow_on_green_lerobotv21" \
    "$SCRIPT_DIR/datasets/put_yellow_on_green_lerobotv21" \
    "$SCRIPT_DIR/data/put_yellow_on_green_lerobotv21" \
    "$HOME/Projects/Evo/Dataset/put_yellow_on_green_lerobotv21" \
    "/home/mrblue/Projects/Evo/Dataset/put_yellow_on_green_lerobotv21"
  do
    if [[ -d "$candidate" ]]; then
      DATASET_BASE="$candidate"
      break
    fi
  done
fi

# --- Validate dataset ---
if [[ -z "${DATASET_BASE:-}" ]]; then
  echo "ERROR: DATASET_BASE is not set and no default dataset path was found." >&2
  echo "Please set DATASET_BASE to the directory that contains s0-s9." >&2
  exit 1
fi

missing_sessions=()
for session_idx in {0..9}; do
  if [[ ! -d "$DATASET_BASE/s${session_idx}" ]]; then
    missing_sessions+=("s${session_idx}")
  fi
done
if (( ${#missing_sessions[@]} > 0 )); then
  echo "ERROR: Dataset not found at $DATASET_BASE" >&2
  echo "Missing sessions: ${missing_sessions[*]}" >&2
  exit 1
fi

# --- Generate runtime dataset config so the user does not need to edit 10 absolute paths by hand ---
GENERATED_DATASET_CONFIG="$(mktemp /tmp/so101_dataset_config.XXXXXX.yaml)"
export DATASET_TEMPLATE_CONFIG
export DATASET_BASE
export GENERATED_DATASET_CONFIG
python3 - <<'PY'
from pathlib import Path
import os
import re

template_path = Path(os.environ["DATASET_TEMPLATE_CONFIG"])
dataset_base = Path(os.environ["DATASET_BASE"])
output_path = Path(os.environ["GENERATED_DATASET_CONFIG"])

text = template_path.read_text(encoding="utf-8")
for session_idx in range(10):
    session = f"s{session_idx}"
    text = re.sub(
        rf"(^\s*path:\s*).*/{session}\s*$",
        rf"\1{dataset_base / session}",
        text,
        flags=re.MULTILINE,
    )
output_path.write_text(text, encoding="utf-8")
PY
trap 'rm -f "$GENERATED_DATASET_CONFIG"' EXIT

# --- Core paths ---
export REPO_DIR
export DATASET_DIR="${DATASET_BASE}/s0"
export DATASET_CONFIG="$GENERATED_DATASET_CONFIG"

# --- Run directories ---
export RUN_ROOT="${RUN_ROOT:-$SCRIPT_DIR/runs/so101_put_yellow_on_green}"
export RUN_NAME="${RUN_NAME:-so101_put_yellow_stage1}"
export STAGE2_RUN_NAME="${STAGE2_RUN_NAME:-so101_put_yellow_stage2}"

# --- Hardware ---
export NUM_PROCESSES="${NUM_PROCESSES:-1}"
export NUM_MACHINES="${NUM_MACHINES:-1}"
export TRAIN_PYTHON="${TRAIN_PYTHON:-python3}"
if [[ -z "${USE_DEEPSPEED:-}" ]]; then
  if python3 -c "import deepspeed" >/dev/null 2>&1; then
    export USE_DEEPSPEED=1
  else
    export USE_DEEPSPEED=0
  fi
fi
export DS_CONFIG="${DS_CONFIG:-$REPO_DIR/ds_config.json}"

# --- SO101 dimensions (6-DOF) ---
export STATE_DIM=6
export PER_ACTION_DIM=6

# --- Training hyperparameters ---
# Stage 1: action head only, larger batch fits in memory
export BATCH_SIZE="${BATCH_SIZE:-16}"
export STAGE1_STEPS="${STAGE1_STEPS:-5000}"
export GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"

# Stage 2: VLM unfrozen, needs smaller batch + grad accumulation
export STAGE2_BATCH_SIZE="${STAGE2_BATCH_SIZE:-2}"
export STAGE2_STEPS="${STAGE2_STEPS:-20000}"
export STAGE2_GRAD_ACCUM_STEPS="${STAGE2_GRAD_ACCUM_STEPS:-4}"

# --- Performance ---
export USE_AUGMENTATION="${USE_AUGMENTATION:-1}"
export AUGMENTATION_MODE="${AUGMENTATION_MODE:-legacy_mix}"
export AUGMENTATION_PROB="${AUGMENTATION_PROB:-0.5}"
export USE_CACHED_DATASET="${USE_CACHED_DATASET:-1}"
export VLM_BATCHED_FORWARD="${VLM_BATCHED_FORWARD:-1}"
export EMBEDDER_TENSOR_FASTPATH="${EMBEDDER_TENSOR_FASTPATH:-1}"
export ALLOW_TF32="${ALLOW_TF32:-1}"
export CUDNN_BENCHMARK="${CUDNN_BENCHMARK:-1}"
export FUSED_ADAMW="${FUSED_ADAMW:-1}"
export PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
export CACHE_EXPORT_WORKERS="${CACHE_EXPORT_WORKERS:-12}"
export CACHE_EXPORT_CHUNKSIZE="${CACHE_EXPORT_CHUNKSIZE:-16}"

# --- Logging ---
export DISABLE_SWANLAB="${DISABLE_SWANLAB:-1}"
export SKIP_VIDEO_CHECK="${SKIP_VIDEO_CHECK:-0}"
export SEED="${SEED:-42}"
export ENABLE_TRAIN_MONITOR="${ENABLE_TRAIN_MONITOR:-1}"
export MONITOR_REFRESH_SEC="${MONITOR_REFRESH_SEC:-1.0}"
export FORCE_NORMSTATS="${FORCE_NORMSTATS:-0}"
if [[ -z "${DISABLE_TQDM:-}" ]]; then
  if [[ "$ENABLE_TRAIN_MONITOR" == "1" ]]; then
    export DISABLE_TQDM=1
  else
    export DISABLE_TQDM=0
  fi
fi

# --- Dim mismatch: not needed, config and data both are 6 ---
export ALLOW_DIM_MISMATCH=0

echo "============================================================"
echo "SO101 'Put Yellow on Green' Training"
echo "============================================================"
echo "Mode:              $MODE"
echo "Dataset Base:      $DATASET_BASE"
echo "Dataset Config:    $DATASET_CONFIG"
echo "Run Root:          $RUN_ROOT"
echo "State Dim:         $STATE_DIM"
echo "Per Action Dim:    $PER_ACTION_DIM"
echo "Stage1:            $STAGE1_STEPS steps, batch=$BATCH_SIZE"
echo "Stage2:            $STAGE2_STEPS steps, batch=$STAGE2_BATCH_SIZE x accum=$STAGE2_GRAD_ACCUM_STEPS"
echo "GPUs:              $NUM_PROCESSES"
echo "DeepSpeed:         $USE_DEEPSPEED"
echo "============================================================"

cd "$REPO_DIR"

needs_normstats=0
if [[ "$FORCE_NORMSTATS" == "1" ]]; then
  needs_normstats=1
else
  for session_idx in {0..9}; do
    if [[ ! -f "$DATASET_BASE/s${session_idx}/meta/stats.json" ]]; then
      needs_normstats=1
      break
    fi
  done
fi

if (( needs_normstats == 1 )); then
  echo "Generating missing norm_stats via streaming pass..."
  "$TRAIN_PYTHON" dataset/compute_normstats_streaming.py "$DATASET_CONFIG" --action_horizon 50
fi

mkdir -p "$RUN_ROOT"
timestamp="$(date +%Y%m%d_%H%M%S)"
launcher_log="$RUN_ROOT/launcher_${timestamp}.log"

./scripts/train_lerobotv21_pipeline.sh "$MODE" >"$launcher_log" 2>&1 &
train_pid=$!

cleanup_child() {
  if kill -0 "$train_pid" >/dev/null 2>&1; then
    kill "$train_pid" >/dev/null 2>&1 || true
    wait "$train_pid" 2>/dev/null || true
  fi
}

trap cleanup_child INT TERM

if [[ "$ENABLE_TRAIN_MONITOR" == "1" && -t 1 ]]; then
  "$TRAIN_PYTHON" scripts/train_terminal_monitor.py \
    --run-root "$RUN_ROOT" \
    --pid "$train_pid" \
    --launcher-log "$launcher_log" \
    --mode "$MODE" \
    --stage1-steps "$STAGE1_STEPS" \
    --stage2-steps "$STAGE2_STEPS" \
    --refresh-sec "$MONITOR_REFRESH_SEC"
  wait "$train_pid"
  exit_code=$?
else
  wait "$train_pid"
  exit_code=$?
fi
trap - INT TERM

echo
echo "Launcher log: $launcher_log"
exit "$exit_code"

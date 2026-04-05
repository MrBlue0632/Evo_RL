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
#   BATCH_SIZE=16         # Stage1 batch size
#   STAGE1_STEPS=5000     # Stage1 training steps
#   STAGE2_STEPS=80000    # Stage2 training steps
#   RUN_ROOT=/path/runs   # Output directory for checkpoints & logs
# ============================================================

MODE="${1:-all}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$SCRIPT_DIR/Evo_1"
DATASET_TEMPLATE_CONFIG="${REPO_DIR}/config/so101.yaml"

if [[ -z "${DATASET_BASE:-}" ]]; then
  for candidate in \
    "$SCRIPT_DIR/Dataset/put_yellow_on_green_lerobotv21" \
    "$SCRIPT_DIR/datasets/put_yellow_on_green_lerobotv21" \
    "$SCRIPT_DIR/data/put_yellow_on_green_lerobotv21" \
    "$HOME/Projects/Dataset/put_yellow_on_green_lerobotv21" \
    "$HOME/Projects/Evo/Dataset/put_yellow_on_green_lerobotv21" \
    "/home/zyl5090/Projects/Dataset/put_yellow_on_green_lerobotv21" \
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

# --- Unified training defaults ---
TRAINCONFIG_PYTHON="${TRAINCONFIG_PYTHON:-python3}"
trainconfig_exports="$(
  "$TRAINCONFIG_PYTHON" "$REPO_DIR/scripts/trainconfig.py" \
    --repo-dir "$REPO_DIR" \
    --run-root "${RUN_ROOT:-$SCRIPT_DIR/runs/so101_put_yellow_on_green}" \
    --run-name "${RUN_NAME:-so101_put_yellow_stage1}" \
    --stage2-run-name "${STAGE2_RUN_NAME:-so101_put_yellow_stage2}" \
    --print-shell
)"
eval "$trainconfig_exports"

# --- SO101 dimensions (6-DOF) ---
export STATE_DIM=6
export PER_ACTION_DIM=6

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
echo "DeepSpeed Config:  $DS_CONFIG"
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

mkdir -p "$RUN_ROOT" "$CACHE_DIR" "$CKPT_ROOT/stage1" "$CKPT_ROOT/stage2"

if [[ "$USE_DEEPSPEED" == "1" && "$DS_CONFIG" == "$REPO_DIR/ds_config.json" ]]; then
  case "$DEEPSPEED_PRESET" in
    zero2) DS_CONFIG="$REPO_DIR/config/deepspeed/zero2.json" ;;
    zero3) DS_CONFIG="$REPO_DIR/config/deepspeed/zero3.json" ;;
    zero2_offload) DS_CONFIG="$REPO_DIR/config/deepspeed/zero2_offload.json" ;;
    zero3_offload) DS_CONFIG="$REPO_DIR/config/deepspeed/zero3_offload.json" ;;
    *) echo "Unknown DEEPSPEED_PRESET=$DEEPSPEED_PRESET" >&2; exit 1 ;;
  esac
fi

ACCELERATE_CONFIG_FILE="${ACCELERATE_CONFIG_FILE:-}"
if [[ -z "$ACCELERATE_CONFIG_FILE" ]]; then
  ACCELERATE_CONFIG_FILE="$(mktemp /tmp/evo1_accelerate_config.XXXXXX.yaml)"
  export ACCELERATE_CONFIG_FILE
  cleanup_accelerate_config() {
    rm -f "$ACCELERATE_CONFIG_FILE"
  }
  trap cleanup_accelerate_config EXIT

  if [[ "$USE_DEEPSPEED" == "1" ]]; then
    cat > "$ACCELERATE_CONFIG_FILE" <<EOF
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: DEEPSPEED
downcast_bf16: 'no'
enable_cpu_affinity: false
machine_rank: ${MACHINE_RANK}
main_training_function: main
num_machines: ${NUM_MACHINES}
num_processes: ${NUM_PROCESSES}
rdzv_backend: static
same_network: true
use_cpu: false
deepspeed_config:
  deepspeed_config_file: ${DS_CONFIG}
  zero3_init_flag: false
EOF
  else
    distributed_type="NO"
    if (( NUM_PROCESSES > 1 )); then
      distributed_type="MULTI_GPU"
    fi
    cat > "$ACCELERATE_CONFIG_FILE" <<EOF
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: ${distributed_type}
downcast_bf16: 'no'
enable_cpu_affinity: false
machine_rank: ${MACHINE_RANK}
main_training_function: main
num_machines: ${NUM_MACHINES}
num_processes: ${NUM_PROCESSES}
rdzv_backend: static
same_network: true
use_cpu: false
EOF
  fi
fi

export TORCH_NCCL_AVOID_RECORD_STREAMS
export NCCL_ASYNC_ERROR_HANDLING

LAUNCH_CMD=(
  "$TRAIN_PYTHON" -m accelerate.commands.launch
  --config_file "$ACCELERATE_CONFIG_FILE"
  --num_processes "$NUM_PROCESSES"
  --num_machines "$NUM_MACHINES"
)
if (( NUM_PROCESSES > 1 )); then
  LAUNCH_CMD+=(--multi_gpu)
fi
if (( NUM_MACHINES > 1 )); then
  LAUNCH_CMD+=(--machine_rank "$MACHINE_RANK")
  if [[ "$SAME_NETWORK" == "1" ]]; then
    LAUNCH_CMD+=(--same_network)
  fi
  if [[ -n "$MAIN_PROCESS_IP" ]]; then
    LAUNCH_CMD+=(--main_process_ip "$MAIN_PROCESS_IP")
  fi
  if [[ -n "$MAIN_PROCESS_PORT" ]]; then
    LAUNCH_CMD+=(--main_process_port "$MAIN_PROCESS_PORT")
  fi
fi
if [[ -n "$RDZV_BACKEND" ]]; then
  LAUNCH_CMD+=(--rdzv_backend "$RDZV_BACKEND")
fi
if [[ -n "$RDZV_CONF" ]]; then
  LAUNCH_CMD+=(--rdzv_conf "$RDZV_CONF")
fi
if [[ -n "$NUM_CPU_THREADS_PER_PROCESS" ]]; then
  LAUNCH_CMD+=(--num_cpu_threads_per_process "$NUM_CPU_THREADS_PER_PROCESS")
fi
if [[ "$ENABLE_CPU_AFFINITY" == "1" ]]; then
  LAUNCH_CMD+=(--enable_cpu_affinity)
fi

run_video_check() {
  if [[ "$SKIP_VIDEO_CHECK" == "1" ]]; then
    echo "Skipping video validation because SKIP_VIDEO_CHECK=1"
    return 0
  fi

  local checker_args=(
    scripts/check_lerobot_videos.py
    --dataset-dir "$DATASET_DIR"
    --report-path "$VIDEO_CHECK_REPORT"
  )
  if [[ "$VIDEO_CHECK_FAIL_FAST" == "1" ]]; then
    checker_args+=(--fail-fast)
  fi

  echo "Validating dataset videos before training..."
  "$VIDEO_CHECK_PYTHON" "${checker_args[@]}"
}

COMMON_ARGS=(
  scripts/train.py
  --action_head flowmatching
  --augmentation_mode "$AUGMENTATION_MODE"
  --augmentation_prob "$AUGMENTATION_PROB"
  --lr "$LR"
  --dropout "$DROPOUT"
  --weight_decay "$WEIGHT_DECAY"
  --batch_size "$BATCH_SIZE"
  --image_size "$IMAGE_SIZE"
  --log_interval "$LOG_INTERVAL"
  --warmup_steps "$WARMUP_STEPS"
  --grad_clip_norm "$GRAD_CLIP_NORM"
  --num_layers "$NUM_LAYERS"
  --horizon "$HORIZON"
  --disable_wandb
  --disable_swanlab
  --vlm_name "$VLM_NAME"
  --dataset_config_path "$DATASET_CONFIG"
  --cache_dir "$CACHE_DIR"
  --cache_format "$CACHE_FORMAT"
  --cache_image_codec "$CACHE_IMAGE_CODEC"
  --cache_shard_size_mb "$CACHE_SHARD_SIZE_MB"
  --cache_export_workers "$CACHE_EXPORT_WORKERS"
  --cache_export_chunksize "$CACHE_EXPORT_CHUNKSIZE"
  --dataset_num_workers "$DATASET_NUM_WORKERS"
  --num_workers "$NUM_WORKERS"
  --prefetch_factor "$PREFETCH_FACTOR"
  --gradient_accumulation_steps "$GRAD_ACCUM_STEPS"
  --seed "$SEED"
  --swanlab_project "$SWANLAB_PROJECT"
  --per_action_dim "$PER_ACTION_DIM"
  --state_dim "$STATE_DIM"
)

if [[ "$USE_AUGMENTATION" == "1" ]]; then
  COMMON_ARGS+=(--use_augmentation)
fi
if [[ "$USE_CACHED_DATASET" != "1" ]]; then
  COMMON_ARGS+=(--no_use_cached_dataset)
fi
if [[ "$DISABLE_SWANLAB" != "1" ]]; then
  FILTERED_ARGS=()
  for arg in "${COMMON_ARGS[@]}"; do
    if [[ "$arg" != "--disable_swanlab" ]]; then
      FILTERED_ARGS+=("$arg")
    fi
  done
  COMMON_ARGS=("${FILTERED_ARGS[@]}")
fi
if [[ "$AUTO_EXPORT_CACHED_DATASET" != "1" ]]; then
  COMMON_ARGS+=(--no_auto_export_cached_dataset)
fi
if [[ "$DISABLE_PIN_MEMORY" == "1" ]]; then
  COMMON_ARGS+=(--disable_pin_memory)
fi
if [[ "$DISABLE_PERSISTENT_WORKERS" == "1" ]]; then
  COMMON_ARGS+=(--disable_persistent_workers)
fi
if [[ "$VLM_BATCHED_FORWARD" == "1" ]]; then
  COMMON_ARGS+=(--vlm_batched_forward)
else
  COMMON_ARGS+=(--no_vlm_batched_forward)
fi
if [[ "$EMBEDDER_TENSOR_FASTPATH" == "1" ]]; then
  COMMON_ARGS+=(--embedder_tensor_fastpath)
else
  COMMON_ARGS+=(--no_embedder_tensor_fastpath)
fi
if [[ "$ALLOW_TF32" == "1" ]]; then
  COMMON_ARGS+=(--allow_tf32)
else
  COMMON_ARGS+=(--disable_tf32)
fi
if [[ "$CUDNN_BENCHMARK" == "1" ]]; then
  COMMON_ARGS+=(--cudnn_benchmark)
else
  COMMON_ARGS+=(--disable_cudnn_benchmark)
fi
if [[ "$DISABLE_TQDM" == "1" ]]; then
  COMMON_ARGS+=(--disable_tqdm)
fi
if [[ "$FUSED_ADAMW" == "1" ]]; then
  COMMON_ARGS+=(--fused_adamw)
else
  COMMON_ARGS+=(--no_fused_adamw)
fi

resolve_stage1_resume_path() {
  if [[ -n "$STAGE2_RESUME_PATH" ]]; then
    echo "$STAGE2_RESUME_PATH"
    return 0
  fi

  local preferred_path="$CKPT_ROOT/stage1/step_${STAGE1_STEPS}"
  if [[ -f "$preferred_path/checkpoint.pt" ]]; then
    echo "$preferred_path"
    return 0
  fi

  local final_path="$CKPT_ROOT/stage1/step_final"
  if [[ -f "$final_path/checkpoint.pt" ]]; then
    echo "$final_path"
    return 0
  fi

  local latest_step_num=-1
  local latest_step_path=""
  while IFS= read -r step_dir; do
    local step_name step_suffix
    step_name="$(basename "$step_dir")"
    step_suffix="${step_name#step_}"
    if [[ "$step_suffix" =~ ^[0-9]+$ ]] && [[ -f "$step_dir/checkpoint.pt" ]]; then
      if (( step_suffix > latest_step_num )); then
        latest_step_num="$step_suffix"
        latest_step_path="$step_dir"
      fi
    fi
  done < <(find "$CKPT_ROOT/stage1" -maxdepth 1 -mindepth 1 -type d -name 'step_*' 2>/dev/null)

  if [[ -n "$latest_step_path" ]]; then
    echo "$latest_step_path"
    return 0
  fi

  echo "No usable stage1 checkpoint found under $CKPT_ROOT/stage1" >&2
  echo "You can set STAGE2_RESUME_PATH explicitly." >&2
  return 1
}

run_stage1() {
  "${LAUNCH_CMD[@]}" "${COMMON_ARGS[@]}" \
    --ckpt_interval "$STAGE1_CKPT_INTERVAL" \
    --run_name "$RUN_NAME" \
    --max_steps "$STAGE1_STEPS" \
    --finetune_action_head \
    --save_dir "$CKPT_ROOT/stage1"
}

run_stage2() {
  local stage2_args=()
  if [[ "$STAGE2_INIT_FROM_SCRATCH" != "1" ]]; then
    local stage2_resume_path
    stage2_resume_path="$(resolve_stage1_resume_path)"
    echo "Stage2 resume checkpoint: $stage2_resume_path"
    stage2_args+=(--resume --resume_pretrain --resume_path "$stage2_resume_path")
  fi

  "${LAUNCH_CMD[@]}" "${COMMON_ARGS[@]}" \
    --batch_size "$STAGE2_BATCH_SIZE" \
    --gradient_accumulation_steps "$STAGE2_GRAD_ACCUM_STEPS" \
    --ckpt_interval "$STAGE2_CKPT_INTERVAL" \
    --run_name "$STAGE2_RUN_NAME" \
    --max_steps "$STAGE2_STEPS" \
    --finetune_vlm \
    --finetune_action_head \
    --save_dir "$CKPT_ROOT/stage2" \
    "${stage2_args[@]}"
}

run_resume() {
  if [[ -z "$RESUME_PATH" ]]; then
    echo "Please set RESUME_PATH for resume mode." >&2
    exit 1
  fi
  "${LAUNCH_CMD[@]}" "${COMMON_ARGS[@]}" \
    --batch_size "$STAGE2_BATCH_SIZE" \
    --gradient_accumulation_steps "$STAGE2_GRAD_ACCUM_STEPS" \
    --ckpt_interval "$STAGE2_CKPT_INTERVAL" \
    --run_name "$STAGE2_RUN_NAME" \
    --max_steps "$STAGE2_STEPS" \
    --finetune_vlm \
    --finetune_action_head \
    --save_dir "$CKPT_ROOT/stage2" \
    --resume \
    --resume_path "$RESUME_PATH"
}

timestamp="$(date +%Y%m%d_%H%M%S)"
launcher_log="$RUN_ROOT/launcher_${timestamp}.log"
run_mode() {
  case "$MODE" in
    validate)
      run_video_check
      ;;
    stage1)
      run_video_check
      run_stage1
      ;;
    stage2)
      run_video_check
      run_stage2
      ;;
    resume)
      run_video_check
      run_resume
      ;;
    all)
      run_video_check
      run_stage1
      run_stage2
      ;;
    *)
      echo "Unknown mode: $MODE (use validate|stage1|stage2|resume|all)" >&2
      exit 1
      ;;
  esac
}

run_mode >"$launcher_log" 2>&1 &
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

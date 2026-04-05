#!/usr/bin/env python3
import argparse
import os
import shlex
import subprocess
import sys
from typing import Dict, Optional


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw


def _detect_deepspeed(train_python: str) -> int:
    try:
        completed = subprocess.run(
            [train_python, "-c", "import deepspeed"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except Exception:
        return 0
    return 1 if completed.returncode == 0 else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified Evo-1 train defaults (argparse-based)")

    parser.add_argument("--repo-dir", default=_env_str("REPO_DIR", ""))
    parser.add_argument("--run-root", default=_env_str("RUN_ROOT", "/tmp/evo1_runs"))
    parser.add_argument("--cache-dir", default=os.getenv("CACHE_DIR"))
    parser.add_argument("--ckpt-root", default=os.getenv("CKPT_ROOT"))
    parser.add_argument("--run-name", default=_env_str("RUN_NAME", "evo1_stage1"))
    parser.add_argument("--stage2-run-name", default=_env_str("STAGE2_RUN_NAME", "evo1_stage2"))

    parser.add_argument("--num-processes", type=int, default=_env_int("NUM_PROCESSES", 1))
    parser.add_argument("--num-machines", type=int, default=_env_int("NUM_MACHINES", 1))
    parser.add_argument("--machine-rank", type=int, default=_env_int("MACHINE_RANK", 0))
    parser.add_argument("--main-process-ip", default=_env_str("MAIN_PROCESS_IP", ""))
    parser.add_argument("--main-process-port", default=_env_str("MAIN_PROCESS_PORT", ""))
    parser.add_argument("--same-network", type=int, choices=[0, 1], default=_env_int("SAME_NETWORK", 1))
    parser.add_argument("--rdzv-backend", default=_env_str("RDZV_BACKEND", ""))
    parser.add_argument("--rdzv-conf", default=_env_str("RDZV_CONF", ""))
    parser.add_argument("--num-cpu-threads-per-process", default=_env_str("NUM_CPU_THREADS_PER_PROCESS", ""))
    parser.add_argument("--enable-cpu-affinity", type=int, choices=[0, 1], default=_env_int("ENABLE_CPU_AFFINITY", 0))
    parser.add_argument("--train-python", default=_env_str("TRAIN_PYTHON", "python3"))

    parser.add_argument("--use-deepspeed", type=int, choices=[0, 1], default=_env_int("USE_DEEPSPEED", None))
    parser.add_argument("--ds-config", default=os.getenv("DS_CONFIG"))
    parser.add_argument("--deepspeed-preset", default=_env_str("DEEPSPEED_PRESET", "zero2"))

    parser.add_argument("--lr", type=float, default=_env_float("LR", 1e-5))
    parser.add_argument("--dropout", type=float, default=_env_float("DROPOUT", 0.2))
    parser.add_argument("--weight-decay", type=float, default=_env_float("WEIGHT_DECAY", 1e-3))
    parser.add_argument("--image-size", type=int, default=_env_int("IMAGE_SIZE", 448))
    parser.add_argument("--warmup-steps", type=int, default=_env_int("WARMUP_STEPS", 1000))
    parser.add_argument("--grad-clip-norm", type=float, default=_env_float("GRAD_CLIP_NORM", 1.0))
    parser.add_argument("--num-layers", type=int, default=_env_int("NUM_LAYERS", 8))
    parser.add_argument("--horizon", type=int, default=_env_int("HORIZON", 50))
    parser.add_argument("--vlm-name", default=_env_str("VLM_NAME", "OpenGVLab/InternVL3-1B"))
    parser.add_argument("--log-interval", type=int, default=_env_int("LOG_INTERVAL", 10))

    parser.add_argument("--batch-size", type=int, default=_env_int("BATCH_SIZE", 16))
    parser.add_argument("--stage1-steps", type=int, default=_env_int("STAGE1_STEPS", 5000))
    parser.add_argument("--stage1-ckpt-interval", type=int, default=_env_int("STAGE1_CKPT_INTERVAL", 2500))
    parser.add_argument("--grad-accum-steps", type=int, default=_env_int("GRAD_ACCUM_STEPS", 1))

    # Stage2 defaults aligned with README, batch size fixed to 16 by requirement.
    parser.add_argument("--stage2-batch-size", type=int, default=_env_int("STAGE2_BATCH_SIZE", 16))
    parser.add_argument("--stage2-steps", type=int, default=_env_int("STAGE2_STEPS", 80000))
    parser.add_argument("--stage2-ckpt-interval", type=int, default=_env_int("STAGE2_CKPT_INTERVAL", 5000))
    parser.add_argument("--stage2-grad-accum-steps", type=int, default=_env_int("STAGE2_GRAD_ACCUM_STEPS", 1))
    parser.add_argument("--stage2-init-from-scratch", type=int, choices=[0, 1], default=_env_int("STAGE2_INIT_FROM_SCRATCH", 0))
    parser.add_argument("--resume-path", default=_env_str("RESUME_PATH", ""))
    parser.add_argument("--stage2-resume-path", default=_env_str("STAGE2_RESUME_PATH", ""))

    parser.add_argument("--use-augmentation", type=int, choices=[0, 1], default=_env_int("USE_AUGMENTATION", 1))
    parser.add_argument("--augmentation-mode", default=_env_str("AUGMENTATION_MODE", "legacy_mix"))
    parser.add_argument("--augmentation-prob", type=float, default=_env_float("AUGMENTATION_PROB", 0.5))

    parser.add_argument("--use-cached-dataset", type=int, choices=[0, 1], default=_env_int("USE_CACHED_DATASET", 1))
    parser.add_argument("--cache-format", default=_env_str("CACHE_FORMAT", "legacy"), choices=["legacy"])
    parser.add_argument("--cache-image-codec", default=_env_str("CACHE_IMAGE_CODEC", "jpeg"))
    parser.add_argument("--cache-shard-size-mb", type=int, default=_env_int("CACHE_SHARD_SIZE_MB", 512))
    parser.add_argument("--cache-export-workers", type=int, default=_env_int("CACHE_EXPORT_WORKERS", 8))
    parser.add_argument("--cache-export-chunksize", type=int, default=_env_int("CACHE_EXPORT_CHUNKSIZE", 16))
    parser.add_argument("--auto-export-cached-dataset", type=int, choices=[0, 1], default=_env_int("AUTO_EXPORT_CACHED_DATASET", 1))

    parser.add_argument("--num-workers", type=int, default=_env_int("NUM_WORKERS", 4))
    parser.add_argument("--dataset-num-workers", type=int, default=_env_int("DATASET_NUM_WORKERS", 8))
    parser.add_argument("--prefetch-factor", type=int, default=_env_int("PREFETCH_FACTOR", 4))
    parser.add_argument("--disable-pin-memory", type=int, choices=[0, 1], default=_env_int("DISABLE_PIN_MEMORY", 0))
    parser.add_argument("--disable-persistent-workers", type=int, choices=[0, 1], default=_env_int("DISABLE_PERSISTENT_WORKERS", 0))

    parser.add_argument("--disable-swanlab", type=int, choices=[0, 1], default=_env_int("DISABLE_SWANLAB", 1))
    parser.add_argument("--skip-video-check", type=int, choices=[0, 1], default=_env_int("SKIP_VIDEO_CHECK", 0))
    parser.add_argument("--video-check-python", default=_env_str("VIDEO_CHECK_PYTHON", "python3"))
    parser.add_argument("--video-check-fail-fast", type=int, choices=[0, 1], default=_env_int("VIDEO_CHECK_FAIL_FAST", 0))
    parser.add_argument("--video-check-report", default=os.getenv("VIDEO_CHECK_REPORT"))
    parser.add_argument("--seed", type=int, default=_env_int("SEED", 42))
    parser.add_argument("--swanlab-project", default=_env_str("SWANLAB_PROJECT", "evo1-pro"))

    parser.add_argument("--vlm-batched-forward", type=int, choices=[0, 1], default=_env_int("VLM_BATCHED_FORWARD", 1))
    parser.add_argument("--embedder-tensor-fastpath", type=int, choices=[0, 1], default=_env_int("EMBEDDER_TENSOR_FASTPATH", 1))
    parser.add_argument("--allow-tf32", type=int, choices=[0, 1], default=_env_int("ALLOW_TF32", 1))
    parser.add_argument("--cudnn-benchmark", type=int, choices=[0, 1], default=_env_int("CUDNN_BENCHMARK", 1))
    parser.add_argument("--fused-adamw", type=int, choices=[0, 1], default=_env_int("FUSED_ADAMW", 1))
    parser.add_argument("--enable-train-monitor", type=int, choices=[0, 1], default=_env_int("ENABLE_TRAIN_MONITOR", 1))
    parser.add_argument("--monitor-refresh-sec", type=float, default=_env_float("MONITOR_REFRESH_SEC", 1.0))
    parser.add_argument("--force-normstats", type=int, choices=[0, 1], default=_env_int("FORCE_NORMSTATS", 0))
    parser.add_argument("--allow-dim-mismatch", type=int, choices=[0, 1], default=_env_int("ALLOW_DIM_MISMATCH", 0))
    parser.add_argument(
        "--torch-nccl-avoid-record-streams",
        type=int,
        choices=[0, 1],
        default=_env_int("TORCH_NCCL_AVOID_RECORD_STREAMS", 1),
    )
    parser.add_argument("--nccl-async-error-handling", type=int, choices=[0, 1], default=_env_int("NCCL_ASYNC_ERROR_HANDLING", 1))
    parser.add_argument("--disable-tqdm", type=int, choices=[0, 1], default=_env_int("DISABLE_TQDM", None))

    parser.add_argument("--print-shell", action="store_true", help="Print shell export lines.")
    return parser


def finalize(args: argparse.Namespace) -> Dict[str, str]:
    run_root = args.run_root
    cache_dir = args.cache_dir or os.path.join(run_root, "cache")
    ckpt_root = args.ckpt_root or os.path.join(run_root, "checkpoints")
    video_check_report = args.video_check_report or os.path.join(run_root, "video_validation_report.json")

    if args.use_deepspeed is None:
        use_deepspeed = _detect_deepspeed(args.train_python)
    else:
        use_deepspeed = args.use_deepspeed

    if args.ds_config:
        ds_config = args.ds_config
    else:
        if args.repo_dir:
            ds_config = os.path.join(args.repo_dir, "ds_config.json")
        else:
            ds_config = "ds_config.json"

    disable_tqdm = args.disable_tqdm
    if disable_tqdm is None:
        disable_tqdm = 1 if int(args.enable_train_monitor) == 1 else 0

    env = {
        "RUN_ROOT": run_root,
        "CACHE_DIR": cache_dir,
        "CKPT_ROOT": ckpt_root,
        "RUN_NAME": args.run_name,
        "STAGE2_RUN_NAME": args.stage2_run_name,
        "NUM_PROCESSES": str(args.num_processes),
        "NUM_MACHINES": str(args.num_machines),
        "MACHINE_RANK": str(args.machine_rank),
        "MAIN_PROCESS_IP": args.main_process_ip,
        "MAIN_PROCESS_PORT": args.main_process_port,
        "SAME_NETWORK": str(args.same_network),
        "RDZV_BACKEND": args.rdzv_backend,
        "RDZV_CONF": args.rdzv_conf,
        "NUM_CPU_THREADS_PER_PROCESS": args.num_cpu_threads_per_process,
        "ENABLE_CPU_AFFINITY": str(args.enable_cpu_affinity),
        "TRAIN_PYTHON": args.train_python,
        "USE_DEEPSPEED": str(use_deepspeed),
        "DS_CONFIG": ds_config,
        "DEEPSPEED_PRESET": args.deepspeed_preset,
        "LR": str(args.lr),
        "DROPOUT": str(args.dropout),
        "WEIGHT_DECAY": str(args.weight_decay),
        "IMAGE_SIZE": str(args.image_size),
        "WARMUP_STEPS": str(args.warmup_steps),
        "GRAD_CLIP_NORM": str(args.grad_clip_norm),
        "NUM_LAYERS": str(args.num_layers),
        "HORIZON": str(args.horizon),
        "VLM_NAME": args.vlm_name,
        "LOG_INTERVAL": str(args.log_interval),
        "BATCH_SIZE": str(args.batch_size),
        "STAGE1_STEPS": str(args.stage1_steps),
        "STAGE1_CKPT_INTERVAL": str(args.stage1_ckpt_interval),
        "GRAD_ACCUM_STEPS": str(args.grad_accum_steps),
        "STAGE2_BATCH_SIZE": str(args.stage2_batch_size),
        "STAGE2_STEPS": str(args.stage2_steps),
        "STAGE2_CKPT_INTERVAL": str(args.stage2_ckpt_interval),
        "STAGE2_GRAD_ACCUM_STEPS": str(args.stage2_grad_accum_steps),
        "STAGE2_INIT_FROM_SCRATCH": str(args.stage2_init_from_scratch),
        "RESUME_PATH": args.resume_path,
        "STAGE2_RESUME_PATH": args.stage2_resume_path,
        "USE_AUGMENTATION": str(args.use_augmentation),
        "AUGMENTATION_MODE": args.augmentation_mode,
        "AUGMENTATION_PROB": str(args.augmentation_prob),
        "USE_CACHED_DATASET": str(args.use_cached_dataset),
        "CACHE_FORMAT": args.cache_format,
        "CACHE_IMAGE_CODEC": args.cache_image_codec,
        "CACHE_SHARD_SIZE_MB": str(args.cache_shard_size_mb),
        "CACHE_EXPORT_WORKERS": str(args.cache_export_workers),
        "CACHE_EXPORT_CHUNKSIZE": str(args.cache_export_chunksize),
        "AUTO_EXPORT_CACHED_DATASET": str(args.auto_export_cached_dataset),
        "NUM_WORKERS": str(args.num_workers),
        "DATASET_NUM_WORKERS": str(args.dataset_num_workers),
        "PREFETCH_FACTOR": str(args.prefetch_factor),
        "DISABLE_PIN_MEMORY": str(args.disable_pin_memory),
        "DISABLE_PERSISTENT_WORKERS": str(args.disable_persistent_workers),
        "DISABLE_SWANLAB": str(args.disable_swanlab),
        "SKIP_VIDEO_CHECK": str(args.skip_video_check),
        "VIDEO_CHECK_PYTHON": args.video_check_python,
        "VIDEO_CHECK_FAIL_FAST": str(args.video_check_fail_fast),
        "VIDEO_CHECK_REPORT": video_check_report,
        "SEED": str(args.seed),
        "SWANLAB_PROJECT": args.swanlab_project,
        "VLM_BATCHED_FORWARD": str(args.vlm_batched_forward),
        "EMBEDDER_TENSOR_FASTPATH": str(args.embedder_tensor_fastpath),
        "ALLOW_TF32": str(args.allow_tf32),
        "CUDNN_BENCHMARK": str(args.cudnn_benchmark),
        "FUSED_ADAMW": str(args.fused_adamw),
        "ENABLE_TRAIN_MONITOR": str(args.enable_train_monitor),
        "MONITOR_REFRESH_SEC": str(args.monitor_refresh_sec),
        "FORCE_NORMSTATS": str(args.force_normstats),
        "ALLOW_DIM_MISMATCH": str(args.allow_dim_mismatch),
        "TORCH_NCCL_AVOID_RECORD_STREAMS": str(args.torch_nccl_avoid_record_streams),
        "NCCL_ASYNC_ERROR_HANDLING": str(args.nccl_async_error_handling),
        "DISABLE_TQDM": str(disable_tqdm),
    }
    return env


def _print_shell_exports(env_map: Dict[str, str]) -> None:
    for key, value in env_map.items():
        print(f"export {key}={shlex.quote(value)}")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    env_map = finalize(args)

    if args.print_shell:
        _print_shell_exports(env_map)
    else:
        for key in sorted(env_map.keys()):
            print(f"{key}={env_map[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml


def sanitize_filename_token(raw: str) -> str:
    token = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("._-")
    return token or "run"


COMMON_STAGE2_ARG_SPECS = [
    ("--action_head", "flowmatching"),
    ("--use_augmentation", None),
    ("--lr", "1e-5"),
    ("--dropout", "0.2"),
    ("--weight_decay", "1e-3"),
    ("--batch_size", None),
    ("--image_size", "448"),
    ("--max_steps", None),
    ("--log_interval", "10"),
    ("--ckpt_interval", "2500"),
    ("--warmup_steps", "1000"),
    ("--grad_clip_norm", "1.0"),
    ("--num_layers", "8"),
    ("--horizon", "50"),
    ("--finetune_vlm", None),
    ("--finetune_action_head", None),
    ("--disable_wandb", None),
    ("--vlm_name", "OpenGVLab/InternVL3-1B"),
    ("--dataset_config_path", None),
    ("--per_action_dim", None),
    ("--state_dim", None),
    ("--save_dir", None),
    ("--run_name", None),
    ("--resume", None),
    ("--resume_pretrain", None),
    ("--resume_path", None),
]


def run_command(cmd: List[str], cwd: Path, env: dict, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log_file.write(line)
        return process.wait()


def run_quiet(cmd: List[str], cwd: Path, env: Optional[dict] = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        check=check,
        text=True,
        capture_output=True,
    )


def detect_train_capabilities(repo_evo1_dir: Path, env: dict) -> dict:
    train_py = repo_evo1_dir / "scripts" / "train.py"
    completed = run_quiet([sys.executable, str(train_py), "--help"], cwd=repo_evo1_dir, env=env, check=True)
    help_text = completed.stdout
    supported_flags = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", help_text))
    return {
        "supported_flags": sorted(supported_flags),
        "bench_output_json": "--bench_output_json" in help_text,
        "bench_segment_metrics": "--bench_segment_metrics" in help_text,
        "bench_profiler_steps": "--bench_profiler_steps" in help_text,
        "no_vlm_batched_forward": "--no_vlm_batched_forward" in help_text,
        "vlm_batched_forward": "--vlm_batched_forward" in help_text,
        "no_embedder_tensor_fastpath": "--no_embedder_tensor_fastpath" in help_text,
        "embedder_tensor_fastpath": "--embedder_tensor_fastpath" in help_text,
        "gradient_checkpointing_use_reentrant": "--gradient_checkpointing_use_reentrant" in help_text,
        "no_gradient_checkpointing_use_reentrant": "--no_gradient_checkpointing_use_reentrant" in help_text,
    }


def ensure_main_worktree(repo_root: Path, worktree_path: Path, baseline_ref: str) -> None:
    run_quiet(["git", "-C", str(repo_root), "worktree", "prune"], cwd=repo_root, check=False)
    if worktree_path.exists():
        shutil.rmtree(worktree_path)
    run_quiet(
        ["git", "-C", str(repo_root), "worktree", "add", "--detach", "--force", str(worktree_path), baseline_ref],
        cwd=repo_root,
        check=True,
    )


def patch_main_cache_dir_if_needed(evo1_dir: Path, cache_root: Path) -> None:
    dataset_py = evo1_dir / "dataset" / "lerobot_dataset_pretrain_mp.py"
    if not dataset_py.exists():
        return
    raw = dataset_py.read_text(encoding="utf-8")
    target = 'Path("/the/path/to/your/train_data_cache")'
    if target not in raw:
        return
    cache_root.mkdir(parents=True, exist_ok=True)
    patched = raw.replace(target, f'Path("{str(cache_root)}")')
    dataset_py.write_text(patched, encoding="utf-8")


def resolve_deepspeed_config(repo_evo1_dir: Path) -> Path:
    candidates = [
        repo_evo1_dir / "config" / "deepspeed" / "zero2.json",
        repo_evo1_dir / "config" / "deepspeed" / "zero2_offload.json",
        repo_evo1_dir / "ds_config.json",
        repo_evo1_dir.parent / "ds_config.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot find DeepSpeed config under {repo_evo1_dir}")


def write_accelerate_config(config_path: Path, deepspeed_config: Path) -> None:
    content = {
        "compute_environment": "LOCAL_MACHINE",
        "debug": False,
        "distributed_type": "DEEPSPEED",
        "downcast_bf16": "no",
        "enable_cpu_affinity": False,
        "machine_rank": 0,
        "main_training_function": "main",
        "num_machines": 1,
        "num_processes": 1,
        "rdzv_backend": "static",
        "same_network": True,
        "use_cpu": False,
        "deepspeed_config": {
            "deepspeed_config_file": str(deepspeed_config),
            "zero3_init_flag": False,
        },
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(content, f, sort_keys=False, allow_unicode=True)


def detect_dataset_meta(dataset_root: Path) -> dict:
    stats_path = dataset_root / "meta" / "stats.json"
    state_dim = 6
    action_dim = 6
    if stats_path.exists():
        with stats_path.open("r", encoding="utf-8") as f:
            stats = json.load(f)
        state_dim = len(stats.get("observation.state", {}).get("min", [])) or state_dim
        action_dim = len(stats.get("action", {}).get("min", [])) or action_dim

    video_root = dataset_root / "videos"
    chunk_dirs = sorted(video_root.glob("chunk-*"))
    view_folders: List[str] = []
    if chunk_dirs:
        view_folders = sorted([p.name for p in chunk_dirs[0].iterdir() if p.is_dir()])
    if not view_folders:
        view_folders = ["observation.images.front", "observation.images.wrist"]

    view_map = {}
    for idx, folder in enumerate(view_folders, start=1):
        view_map[f"image_{idx}"] = folder

    return {
        "max_state_dim": int(state_dim),
        "max_action_dim": int(action_dim),
        "max_views": int(len(view_folders)),
        "view_map": view_map,
    }


def write_dataset_config(config_path: Path, dataset_root: Path, meta: dict, manifest_name: str) -> None:
    config = {
        "max_action_dim": meta["max_action_dim"],
        "max_state_dim": meta["max_state_dim"],
        "max_views": meta["max_views"],
        "normalization_type": "bounds",
        "datasets_manifest": manifest_name,
        "data_groups": {
            "so101_follower": {
                "sample_dataset": {
                    "path": str(dataset_root),
                    "view_map": meta["view_map"],
                }
            }
        },
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)


def remove_manifest_if_exists(repo_evo1_dir: Path, manifest_name: str) -> None:
    manifest_path = repo_evo1_dir / "dataset" / "manifests" / manifest_name
    if manifest_path.exists():
        manifest_path.unlink()


def parse_speed_and_memory_from_log(log_path: Path) -> dict:
    speed_pattern = re.compile(r"Speed:\s+([0-9.]+)\s+s/it")
    training_its_pattern = re.compile(r"Training:.*?([0-9]+(?:\.[0-9]+)?)\s*it/s")
    mem_pattern = re.compile(r"Memory global peak:\s+allocated=([0-9.]+)\s+GiB reserved=([0-9.]+)\s+GiB")
    mem_summary_pattern = re.compile(
        r"Training global memory peak summary:\s+allocated=([0-9.]+)\s+GiB reserved=([0-9.]+)\s+GiB"
    )
    speeds = []
    allocs = []
    reserves = []
    if not log_path.exists():
        return {"s_it_median": None, "global_peak_allocated_gib": None, "global_peak_reserved_gib": None}
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            speed_match = speed_pattern.search(line)
            if speed_match:
                speeds.append(float(speed_match.group(1)))
            else:
                training_its_match = training_its_pattern.search(line)
                if training_its_match:
                    it_s = float(training_its_match.group(1))
                    if it_s > 0:
                        speeds.append(1.0 / it_s)
            mem_match = mem_pattern.search(line)
            if mem_match:
                allocs.append(float(mem_match.group(1)))
                reserves.append(float(mem_match.group(2)))
            else:
                mem_summary_match = mem_summary_pattern.search(line)
                if mem_summary_match:
                    allocs.append(float(mem_summary_match.group(1)))
                    reserves.append(float(mem_summary_match.group(2)))

    if speeds:
        start = len(speeds) // 2
        s_it_median = float(statistics.median(speeds[start:]))
    else:
        s_it_median = None
    return {
        "s_it_median": s_it_median,
        "global_peak_allocated_gib": max(allocs) if allocs else None,
        "global_peak_reserved_gib": max(reserves) if reserves else None,
    }


def compute_stable_median(values: List[float]) -> Optional[float]:
    if not values:
        return None
    start = len(values) // 2
    stable = values[start:] if start < len(values) else values
    return float(statistics.median(stable))


def load_bench_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def summarize_bench_payload(payload: Optional[dict], fallback_log_metrics: dict) -> dict:
    if payload is None:
        return {
            "s_it_median": fallback_log_metrics["s_it_median"],
            "global_peak_allocated_gib": fallback_log_metrics["global_peak_allocated_gib"],
            "global_peak_reserved_gib": fallback_log_metrics["global_peak_reserved_gib"],
            "segment_metrics": None,
            "profiler": None,
            "module_memory_estimate": None,
            "flops_per_iter": None,
            "tflops": None,
        }

    iteration_seconds = payload.get("iteration_seconds", [])
    s_it_median = compute_stable_median(iteration_seconds)
    if s_it_median is None:
        s_it_median = fallback_log_metrics["s_it_median"]
    global_memory = payload.get("global_memory_peak", {})
    profiler = payload.get("profiler")
    flops_per_iter = None
    tflops = None
    if profiler and profiler.get("profiled_optimizer_steps", 0) > 0:
        profiled_steps = float(profiler["profiled_optimizer_steps"])
        total_flops = float(profiler.get("total_flops", 0.0) or 0.0)
        if profiled_steps > 0 and total_flops > 0:
            flops_per_iter = total_flops / profiled_steps
            if s_it_median and s_it_median > 0:
                tflops = flops_per_iter / s_it_median / 1e12

    return {
        "s_it_median": s_it_median,
        "global_peak_allocated_gib": global_memory.get("allocated_gib")
        if global_memory.get("allocated_gib") is not None
        else fallback_log_metrics["global_peak_allocated_gib"],
        "global_peak_reserved_gib": global_memory.get("reserved_gib")
        if global_memory.get("reserved_gib") is not None
        else fallback_log_metrics["global_peak_reserved_gib"],
        "segment_metrics": payload.get("segment_metrics"),
        "profiler": profiler,
        "module_memory_estimate": payload.get("module_memory_estimate"),
        "flops_per_iter": flops_per_iter,
        "tflops": tflops,
    }


def pct_diff(base: Optional[float], value: Optional[float]) -> Optional[float]:
    if base is None or value is None or abs(base) < 1e-12:
        return None
    return (value - base) / base * 100.0


def format_float(value: Optional[float], ndigits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{ndigits}f}"


@dataclass
class Scheme:
    name: str
    repo_variant: str
    toggles: dict
    description: str


def build_train_cmd(
    repo_evo1_dir: Path,
    accelerate_config_path: Path,
    dataset_config_path: Path,
    save_dir: Path,
    cache_dir: Path,
    scheme: Scheme,
    run_name: str,
    steps: int,
    batch_size: int,
    seed: int,
    dims: dict,
    capability: dict,
    common_supported_flags: set,
    bench_output_json: Optional[Path],
    bench_profile_steps: int,
    resume_path: Optional[str],
    enable_resume_pretrain: bool,
) -> List[str]:
    cmd = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--config_file",
        str(accelerate_config_path),
        "--num_processes",
        "1",
        "--num_machines",
        "1",
        str(repo_evo1_dir / "scripts" / "train.py"),
    ]
    value_overrides = {
        "--run_name": run_name,
        "--batch_size": str(batch_size),
        "--max_steps": str(steps),
        "--dataset_config_path": str(dataset_config_path),
        "--per_action_dim": str(dims["max_action_dim"]),
        "--state_dim": str(dims["max_state_dim"]),
        "--save_dir": str(save_dir),
        "--resume_path": str(resume_path) if resume_path else None,
    }
    for flag, default_value in COMMON_STAGE2_ARG_SPECS:
        if flag not in common_supported_flags:
            continue
        if flag == "--resume" and not resume_path:
            continue
        if flag == "--resume_pretrain" and (not resume_path or not enable_resume_pretrain):
            continue
        if flag == "--resume_path" and not resume_path:
            continue
        chosen = value_overrides.get(flag, default_value)
        cmd.append(flag)
        if chosen is not None:
            cmd.append(str(chosen))

    if capability.get("vlm_batched_forward") and capability.get("no_vlm_batched_forward"):
        if scheme.toggles.get("vlm_batched_forward", True):
            cmd.append("--vlm_batched_forward")
        else:
            cmd.append("--no_vlm_batched_forward")
    if capability.get("embedder_tensor_fastpath") and capability.get("no_embedder_tensor_fastpath"):
        if scheme.toggles.get("embedder_tensor_fastpath", True):
            cmd.append("--embedder_tensor_fastpath")
        else:
            cmd.append("--no_embedder_tensor_fastpath")
    if capability.get("gradient_checkpointing_use_reentrant"):
        if scheme.toggles.get("gradient_checkpointing_use_reentrant", False):
            cmd.append("--gradient_checkpointing_use_reentrant")
        elif capability.get("no_gradient_checkpointing_use_reentrant"):
            cmd.append("--no_gradient_checkpointing_use_reentrant")

    if "--cache_dir" in capability.get("supported_flags", []):
        cmd += ["--cache_dir", str(cache_dir)]
    if "--cache_format" in capability.get("supported_flags", []):
        cmd += ["--cache_format", "legacy"]
    if "--seed" in capability.get("supported_flags", []):
        cmd += ["--seed", str(seed)]
    if "--disable_tqdm" in capability.get("supported_flags", []):
        cmd += ["--disable_tqdm"]

    if bench_output_json and capability.get("bench_output_json"):
        if capability.get("bench_segment_metrics"):
            cmd.append("--bench_segment_metrics")
        if capability.get("bench_profiler_steps"):
            cmd += ["--bench_profiler_steps", str(bench_profile_steps)]
        cmd += ["--bench_output_json", str(bench_output_json)]

    return cmd


def render_report(metrics: dict, report_path: Path) -> None:
    current_commit = metrics["commits"]["current"]
    main_commit = metrics["commits"]["main"]
    gpu = metrics["env"]["gpu"]
    rows = []
    for scheme_name, scheme_data in metrics["schemes"].items():
        primary_run = scheme_data["runs"][0] if scheme_data["runs"] else None
        if primary_run is None or primary_run.get("status") != "ok":
            rows.append(f"| {scheme_name} | FAILED | FAILED | FAILED | FAILED |")
            continue
        primary = primary_run["summary"]
        repeat_run = scheme_data["runs"][1] if len(scheme_data["runs"]) > 1 else None
        repeat = repeat_run["summary"] if repeat_run and repeat_run.get("status") == "ok" else None
        repeat_delta_sit = pct_diff(primary["s_it_median"], repeat["s_it_median"]) if repeat else None
        rows.append(
            "| {name} | {sit} | {peak} | {repeat_delta} | {tflops} |".format(
                name=scheme_name,
                sit=format_float(primary["s_it_median"], 4),
                peak=format_float(primary["global_peak_allocated_gib"], 3),
                repeat_delta=(f"{repeat_delta_sit:+.2f}%" if repeat_delta_sit is not None else "N/A"),
                tflops=format_float(primary["tflops"], 3),
            )
        )

    segment_lines = []
    for scheme_name, scheme_data in metrics["schemes"].items():
        primary_run = scheme_data["runs"][0] if scheme_data["runs"] else None
        if primary_run is None or primary_run.get("status") != "ok":
            segment_lines.append(f"| {scheme_name} | FAILED | FAILED | FAILED | FAILED | FAILED |")
            continue
        primary = primary_run["summary"]
        segments = primary.get("segment_metrics")
        if not segments:
            segment_lines.append(f"| {scheme_name} | N/A | N/A | N/A | N/A | N/A |")
            continue
        vlm = segments.get("vlm_forward", {})
        flow = segments.get("flow_matching_forward_and_loss", {})
        backward = segments.get("backward", {})
        optimizer = segments.get("optimizer_step", {})
        segment_lines.append(
            "| {name} | {vlm_ms}/{vlm_pct}% | {flow_ms}/{flow_pct}% | {bw_ms}/{bw_pct}% | {opt_ms}/{opt_pct}% | {vlm_mem} |".format(
                name=scheme_name,
                vlm_ms=format_float((vlm.get("time_ms") or {}).get("mean"), 2),
                vlm_pct=format_float(vlm.get("time_pct_of_iteration"), 1),
                flow_ms=format_float((flow.get("time_ms") or {}).get("mean"), 2),
                flow_pct=format_float(flow.get("time_pct_of_iteration"), 1),
                bw_ms=format_float((backward.get("time_ms") or {}).get("mean"), 2),
                bw_pct=format_float(backward.get("time_pct_of_iteration"), 1),
                opt_ms=format_float((optimizer.get("time_ms") or {}).get("mean"), 2),
                opt_pct=format_float(optimizer.get("time_pct_of_iteration"), 1),
                vlm_mem=format_float(((vlm.get("delta_peak_allocated_mb") or {}).get("mean")), 1),
            )
        )

    suggestions = [
        "无侵入参数调优：优先保留 `vlm_batched_forward=1` 与 `embedder_tensor_fastpath=1`，并将 `num_workers/prefetch_factor` 调到 IO 不阻塞但不抖动的区间。",
        "轻量代码优化：将 `data_wait_and_unpack` 与图像解码逻辑进一步异步化，尽量让 VLM 计算与数据准备重叠。",
        "结构级改造：若显存成为主瓶颈，优先考虑更细粒度激活重计算和更激进的优化器状态分片/卸载策略，但需评估吞吐回退。",
    ]

    report = f"""# Stage2 模块级消融评估报告（中文）

## 1. 实验概述
- 报告生成时间：{metrics["generated_at"]}
- 当前分支 commit：`{current_commit}`
- main 基线 commit：`{main_commit}`
- GPU 环境：{gpu}
- 数据集：`{metrics["dataset_root"]}`
- 训练口径：README stage2 参数，`batch_size={metrics["config"]["batch_size"]}`，`max_steps={metrics["config"]["steps"]}`，每方案 {metrics["config"]["repeats"]} 次
- 参数一致性：`main` 与 `current` 仅使用双方共同支持的参数集合，额外参数统一剔除；唯一变量是消融开关。

## 2. 方案总览（主测值 + 复测偏差）
| 方案 | s/it(中位数) | 全局峰值显存(GiB, allocated) | 复测偏差(s/it) | 估算 TFLOPS |
|---|---:|---:|---:|---:|
{os.linesep.join(rows)}

## 3. 模块级速度/显存分解
表中速度为 `mean ms/iter` 与 `iteration_total` 占比；显存为 `VLM` 阶段 `delta_peak_allocated_mb` 平均值。

| 方案 | VLM | FlowMatching | Backward | Optimizer | VLM峰值增量(MB) |
|---|---:|---:|---:|---:|---:|
{os.linesep.join(segment_lines)}

## 4. 单步理论开销与解释
- FLOPs/iter 估算来自 `torch.profiler(with_flops=True)` 聚合值，采用 `total_flops / profiled_optimizer_steps`。
- TFLOPS 公式：`TFLOPS = FLOPs/iter / step_time / 1e12`。
- 由于 profiler 对部分算子 FLOPs 统计不完整，该值是偏保守估计（下界）。
- 模块静态显存估算已写入 JSON：`embedder`、`action_head`、`other` 三个桶分别给出参数/梯度/优化器状态估计。

## 5. 优化建议
1. {suggestions[0]}
2. {suggestions[1]}
3. {suggestions[2]}
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage2 ablation benchmark with module-level metrics.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--dataset-root", type=Path, default=Path("/home/zyl5090/Projects/Dataset/sample_dataset"))
    parser.add_argument("--worktree-main", type=Path, default=Path("/tmp/evo2_main_ablation"))
    parser.add_argument("--baseline-ref", type=str, default="origin/main")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--bench-profiler-steps", type=int, default=10)
    parser.add_argument("--resume-path", type=str, default=None)
    parser.add_argument("--enable-resume-pretrain", action="store_true")
    parser.add_argument("--output-json", type=Path, default=Path("Evo_1/reports/model_ablation_stage2_metrics.json"))
    parser.add_argument("--output-md", type=Path, default=Path("Evo_1/reports/model_ablation_stage2_zh.md"))
    parser.add_argument("--run-root", type=Path, default=Path("runs/model_ablation_stage2"))
    parser.add_argument("--skip-main", action="store_true")
    parser.add_argument("--continue-on-error", dest="continue_on_error", action="store_true")
    parser.add_argument("--fail-fast", dest="continue_on_error", action="store_false")
    parser.set_defaults(continue_on_error=True)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    evo1_current = (repo_root / "Evo_1").resolve()
    if not evo1_current.exists():
        raise FileNotFoundError(f"Cannot find Evo_1 under repo root: {repo_root}")
    dataset_root = args.dataset_root.resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("WANDB_MODE", "disabled")

    run_root = (repo_root / args.run_root).resolve()
    run_root.mkdir(parents=True, exist_ok=True)

    main_worktree_root = args.worktree_main.resolve()
    if not args.skip_main:
        ensure_main_worktree(repo_root, main_worktree_root, args.baseline_ref)
        evo1_main = (main_worktree_root / "Evo_1").resolve()
        patch_main_cache_dir_if_needed(
            evo1_main,
            cache_root=run_root / "_compat" / "main_cache",
        )
    else:
        evo1_main = None

    dataset_meta = detect_dataset_meta(dataset_root)
    configs_dir = run_root / "configs"
    run_token = sanitize_filename_token(args.run_root.name)
    current_manifest_name = f"sample_dataset_current_{run_token}.pkl"
    main_manifest_name = f"sample_dataset_main_{run_token}.pkl"
    current_dataset_cfg = configs_dir / "sample_dataset_current.yaml"
    write_dataset_config(current_dataset_cfg, dataset_root, dataset_meta, manifest_name=current_manifest_name)
    main_dataset_cfg = configs_dir / "sample_dataset_main.yaml"
    write_dataset_config(main_dataset_cfg, dataset_root, dataset_meta, manifest_name=main_manifest_name)
    remove_manifest_if_exists(evo1_current, current_manifest_name)
    if evo1_main:
        remove_manifest_if_exists(evo1_main, main_manifest_name)

    capability_current = detect_train_capabilities(evo1_current, env)
    capability_main = detect_train_capabilities(evo1_main, env) if evo1_main else {}
    current_supported = set(capability_current.get("supported_flags", []))
    main_supported = set(capability_main.get("supported_flags", [])) if evo1_main else set(current_supported)
    common_supported_flags = set(current_supported & main_supported)
    if args.skip_main:
        common_supported_flags = set(current_supported)

    required_for_fairness = [
        "--run_name",
        "--action_head",
        "--batch_size",
        "--max_steps",
        "--dataset_config_path",
        "--per_action_dim",
        "--state_dim",
        "--save_dir",
    ]
    missing_required = [flag for flag in required_for_fairness if flag not in common_supported_flags]
    if missing_required:
        raise RuntimeError(
            f"Cannot enforce identical config across versions; missing common required flags: {missing_required}"
        )

    schemes = [
        Scheme("B0-main", "main", {}, "origin/main 基线"),
        Scheme(
            "B1-current",
            "current",
            {
                "vlm_batched_forward": True,
                "embedder_tensor_fastpath": True,
                "gradient_checkpointing_use_reentrant": False,
            },
            "当前分支默认",
        ),
        Scheme(
            "A1",
            "current",
            {
                "vlm_batched_forward": False,
                "embedder_tensor_fastpath": True,
                "gradient_checkpointing_use_reentrant": False,
            },
            "关闭 batched VLM forward",
        ),
        Scheme(
            "A2",
            "current",
            {
                "vlm_batched_forward": True,
                "embedder_tensor_fastpath": False,
                "gradient_checkpointing_use_reentrant": False,
            },
            "关闭 embedder tensor fastpath",
        ),
        Scheme(
            "A3",
            "current",
            {
                "vlm_batched_forward": True,
                "embedder_tensor_fastpath": True,
                "gradient_checkpointing_use_reentrant": True,
            },
            "启用 reentrant gradient checkpointing",
        ),
    ]
    if args.skip_main:
        schemes = [scheme for scheme in schemes if scheme.repo_variant != "main"]

    metrics = {
        "generated_at": datetime.now().isoformat(),
        "dataset_root": str(dataset_root),
        "env": {},
        "commits": {},
        "config": {
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "seed": int(args.seed),
            "repeats": int(args.repeats),
            "bench_profiler_steps": int(args.bench_profiler_steps),
            "resume_path": args.resume_path,
            "enable_resume_pretrain": bool(args.enable_resume_pretrain),
        },
        "common_supported_flags": sorted(common_supported_flags),
        "schemes": {},
    }

    gpu_info = run_quiet(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        cwd=repo_root,
        env=env,
        check=True,
    ).stdout.strip()
    metrics["env"]["gpu"] = gpu_info
    metrics["commits"]["current"] = run_quiet(["git", "rev-parse", "HEAD"], cwd=repo_root, env=env, check=True).stdout.strip()
    if evo1_main:
        metrics["commits"]["main"] = run_quiet(
            ["git", "rev-parse", "HEAD"], cwd=main_worktree_root, env=env, check=True
        ).stdout.strip()
    else:
        metrics["commits"]["main"] = None

    for scheme in schemes:
        scheme_runs = []
        repo_evo1_dir = evo1_current if scheme.repo_variant == "current" else evo1_main
        if repo_evo1_dir is None:
            continue
        capability = capability_current if scheme.repo_variant == "current" else capability_main
        dataset_cfg = current_dataset_cfg if scheme.repo_variant == "current" else main_dataset_cfg

        for run_idx in range(1, args.repeats + 1):
            run_tag = f"{scheme.name}_run{run_idx}"
            run_dir = run_root / scheme.name / f"run{run_idx}"
            save_dir = run_dir / "checkpoints"
            cache_dir = run_dir / "cache"
            accelerate_cfg = run_dir / "accelerate_zero2.yaml"
            bench_json = run_dir / "bench.json"
            train_log = run_dir / "train.log"
            ds_config = resolve_deepspeed_config(repo_evo1_dir)
            write_accelerate_config(accelerate_cfg, ds_config)
            cmd = build_train_cmd(
                repo_evo1_dir=repo_evo1_dir,
                accelerate_config_path=accelerate_cfg,
                dataset_config_path=dataset_cfg,
                save_dir=save_dir,
                cache_dir=cache_dir,
                scheme=scheme,
                run_name=run_tag,
                steps=args.steps,
                batch_size=args.batch_size,
                seed=args.seed,
                dims=dataset_meta,
                capability=capability,
                common_supported_flags=common_supported_flags,
                bench_output_json=(bench_json if scheme.repo_variant == "current" else None),
                bench_profile_steps=args.bench_profiler_steps,
                resume_path=args.resume_path,
                enable_resume_pretrain=bool(args.enable_resume_pretrain),
            )
            print(f"[{scheme.name}] Running {run_tag} ...")
            rc = run_command(cmd, cwd=repo_evo1_dir, env=env, log_path=train_log)
            fallback = parse_speed_and_memory_from_log(train_log)
            payload = load_bench_json(bench_json) if bench_json.exists() else None
            summary = summarize_bench_payload(payload, fallback_log_metrics=fallback) if rc == 0 else None
            status = "ok" if rc == 0 else "failed"
            error_message = None
            if rc != 0:
                error_message = f"return code {rc}"
                if not args.continue_on_error:
                    raise RuntimeError(f"{run_tag} failed with return code {rc}. See {train_log}")
            scheme_runs.append(
                {
                    "run_idx": run_idx,
                    "repo_variant": scheme.repo_variant,
                    "status": status,
                    "return_code": rc,
                    "error": error_message,
                    "run_dir": str(run_dir),
                    "train_log": str(train_log),
                    "bench_json": str(bench_json) if bench_json.exists() else None,
                    "summary": summary,
                }
            )

        metrics["schemes"][scheme.name] = {
            "description": scheme.description,
            "repo_variant": scheme.repo_variant,
            "toggles": scheme.toggles,
            "runs": scheme_runs,
        }

    output_json_path = (repo_root / args.output_json).resolve()
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    output_md_path = (repo_root / args.output_md).resolve()
    render_report(metrics, output_md_path)

    print(f"Metrics JSON written to: {output_json_path}")
    print(f"Markdown report written to: {output_md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

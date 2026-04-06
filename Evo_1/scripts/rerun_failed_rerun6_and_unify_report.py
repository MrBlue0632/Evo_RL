#!/usr/bin/env python3
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


REPO_ROOT = Path("/home/zyl5090/Projects/Evo_2")
EVO1_DIR = REPO_ROOT / "Evo_1"
REPORTS_DIR = EVO1_DIR / "reports"
RUNS_DIR = REPO_ROOT / "runs"
FAILURE_REPORT_DIR = RUNS_DIR / "relaunch_logs" / "failure_reports"
SUPERVISOR_LOG = RUNS_DIR / "relaunch_logs" / "rerun6_supervisor.log"
WORKTREE_MAIN = Path("/tmp/evo2_main_ablation")
BENCHMARK_SCRIPT = EVO1_DIR / "scripts" / "benchmark_stage2_ablation.py"
FINAL_REPORT = REPORTS_DIR / "model_ablation_stage2_zh.md"


@dataclass(frozen=True)
class SchemeSpec:
    name: str
    repo_variant: str
    toggles: Dict[str, bool]
    description: str


SCHEME_SPECS: Dict[str, SchemeSpec] = {
    "B0-main": SchemeSpec("B0-main", "main", {}, "origin/main 基线"),
    "B1-current": SchemeSpec(
        "B1-current",
        "current",
        {
            "vlm_batched_forward": True,
            "embedder_tensor_fastpath": True,
            "gradient_checkpointing_use_reentrant": False,
        },
        "当前分支默认",
    ),
    "A1": SchemeSpec(
        "A1",
        "current",
        {
            "vlm_batched_forward": False,
            "embedder_tensor_fastpath": True,
            "gradient_checkpointing_use_reentrant": False,
        },
        "关闭 batched VLM forward",
    ),
    "A2": SchemeSpec(
        "A2",
        "current",
        {
            "vlm_batched_forward": True,
            "embedder_tensor_fastpath": False,
            "gradient_checkpointing_use_reentrant": False,
        },
        "关闭 embedder tensor fastpath",
    ),
    "A3": SchemeSpec(
        "A3",
        "current",
        {
            "vlm_batched_forward": True,
            "embedder_tensor_fastpath": True,
            "gradient_checkpointing_use_reentrant": True,
        },
        "启用 reentrant gradient checkpointing",
    ),
}


def load_benchmark_module():
    spec = importlib.util.spec_from_file_location("bench_mod", BENCHMARK_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def append_supervisor_log(message: str) -> None:
    SUPERVISOR_LOG.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().isoformat()
    with SUPERVISOR_LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{ts}] {message}\n")


def kill_ollama_runners() -> List[int]:
    cmd = ["bash", "-lc", "pgrep -f 'ollama runner' || true"]
    completed = subprocess.run(cmd, text=True, capture_output=True)
    pids = [int(x) for x in completed.stdout.split() if x.strip().isdigit()]
    if not pids:
        append_supervisor_log("ollama runner not found")
        return []
    killed: List[int] = []
    for pid in pids:
        try:
            os.kill(pid, 9)
            killed.append(pid)
        except ProcessLookupError:
            continue
        except Exception as e:
            append_supervisor_log(f"failed to kill ollama pid={pid}: {e}")
    if killed:
        append_supervisor_log(f"killed ollama runner pids={killed}")
    return killed


def safe_detect_train_capabilities(bench_mod, repo_evo1_dir: Path, env: dict) -> dict:
    try:
        return bench_mod.detect_train_capabilities(repo_evo1_dir, env)
    except Exception as e:
        append_supervisor_log(f"detect_train_capabilities failed for {repo_evo1_dir}: {e}")
        return {
            "supported_flags": [],
            "bench_output_json": False,
            "bench_segment_metrics": False,
            "bench_profiler_steps": False,
            "no_vlm_batched_forward": False,
            "vlm_batched_forward": False,
            "no_embedder_tensor_fastpath": False,
            "embedder_tensor_fastpath": False,
            "gradient_checkpointing_use_reentrant": False,
            "no_gradient_checkpointing_use_reentrant": False,
            "_detect_error": str(e),
        }


def load_metrics(bs: int) -> Tuple[Path, dict]:
    path = REPORTS_DIR / f"model_ablation_stage2_metrics_bs{bs}_rerun6.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics file: {path}")
    return path, json.loads(path.read_text(encoding="utf-8"))


def save_metrics(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def get_failed_cases(metrics: dict, bs: int) -> List[dict]:
    cases = []
    for scheme_name, scheme_data in metrics.get("schemes", {}).items():
        runs = scheme_data.get("runs", [])
        if not runs:
            continue
        run0 = runs[0]
        if run0.get("status") != "ok":
            cases.append(
                {
                    "bs": bs,
                    "scheme": scheme_name,
                    "run": run0,
                    "repo_variant": scheme_data.get("repo_variant"),
                }
            )
    return cases


def extract_error_summary(log_path: Path) -> str:
    if not log_path.exists():
        return "train.log missing"
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    patterns = [
        "CUDA out of memory",
        "has already been reduced",
        "Gradient computed twice",
        "ChildFailedError",
        "Signal 11",
        "AssertionError",
        "RuntimeError",
        "cannot load cache item",
    ]
    hits: List[str] = []
    for line in reversed(lines):
        if any(p in line for p in patterns):
            text = line.strip()
            if text not in hits:
                hits.append(text)
            if len(hits) >= 3:
                break
    if not hits:
        return "No recognized error signature. Check full train.log."
    return " | ".join(reversed(hits))


def write_failure_report(log_path: Path, bs: int, scheme: str, error_summary: str) -> Path:
    FAILURE_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = FAILURE_REPORT_DIR / f"{scheme}_bs{bs}_{ts}.md"
    key_lines = []
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if any(
                s in line
                for s in [
                    "CUDA out of memory",
                    "has already been reduced",
                    "Gradient computed twice",
                    "ChildFailedError",
                    "Signal 11",
                    "AssertionError",
                    "RuntimeError",
                    "cannot load cache item",
                ]
            ):
                key_lines.append(line)
        key_lines = key_lines[-40:]
    gpu_summary = os.popen(
        "nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader"
    ).read().strip()
    gpu_apps = os.popen(
        "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader"
    ).read().strip()
    proc_lines = os.popen(
        "ps -ef | rg 'benchmark_stage2_ablation.py|accelerate.commands.launch|Evo_1/scripts/train.py' | rg -v rg || true"
    ).read().strip()

    report = f"""# 训练失败自动诊断

- 时间: {datetime.now().isoformat()}
- bs: {bs}
- 方案: {scheme}
- 日志: {log_path}
- 摘要: {error_summary}

## 关键错误片段
```text
{os.linesep.join(key_lines) if key_lines else '(no matched lines)'}
```

## GPU快照
```text
{gpu_summary}
---
{gpu_apps}
```

## 活跃训练相关进程
```text
{proc_lines if proc_lines else '(none)'}
```
"""
    out.write_text(report, encoding="utf-8")
    return out


def format_float(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def get_seg_mean(summary: dict, seg_name: str, metric_key: str) -> Optional[float]:
    seg = (summary or {}).get("segment_metrics") or {}
    node = seg.get(seg_name) or {}
    metric = node.get(metric_key) or {}
    if not isinstance(metric, dict):
        return None
    value = metric.get("mean")
    if value is None:
        return None
    return float(value)


def seg_time_ms(summary: dict, seg_name: str) -> Optional[float]:
    return get_seg_mean(summary, seg_name, "time_ms")


def seg_peak_alloc_gb(summary: dict, seg_name: str) -> Optional[float]:
    mb = get_seg_mean(summary, seg_name, "delta_peak_allocated_mb")
    if mb is None:
        return None
    return float(mb) / 1024.0


def seg_other_gb(summary: dict) -> Optional[float]:
    bw = seg_peak_alloc_gb(summary, "backward")
    opt = seg_peak_alloc_gb(summary, "optimizer_step")
    if bw is None and opt is None:
        return None
    return float((bw or 0.0) + (opt or 0.0))


def build_unified_report(metrics_by_bs: Dict[int, dict], out_path: Path) -> None:
    lines: List[str] = []
    now = datetime.now().isoformat()
    lines.append("# Stage2 失败项重跑后统一报告（中文）")
    lines.append("")
    lines.append(f"- 生成时间：{now}")
    lines.append("- 数据来源：`model_ablation_stage2_metrics_bs{1,4,8}_rerun6.json`（失败项已按单次重跑覆盖更新）")
    lines.append("")
    lines.append("## 1. 方案参数差异")
    lines.append("")
    lines.append("| 方案 | 分支 | 参数差异 |")
    lines.append("|---|---|---|")
    for name in ["B0-main", "B1-current", "A1", "A2", "A3"]:
        spec = SCHEME_SPECS[name]
        if not spec.toggles:
            toggle_text = "无（main 基线）"
        else:
            toggle_text = ", ".join(f"{k}={1 if v else 0}" for k, v in spec.toggles.items())
        lines.append(f"| {name} | {spec.repo_variant} | {toggle_text} |")

    lines.append("")
    lines.append("## 2. 各 batch size 下的统一指标（9项）")
    lines.append("")
    lines.append("字段说明：")
    lines.append("- 时间4项：`vlm_ms/it`、`flow_ms/it`、`backward_ms/it`、`total_s/it`")
    lines.append("- 显存5项(GB)：`vlm_mem_gb`、`flow_mem_gb`、`other_mem_gb(Backward+Optimizer)`、`data_mem_gb`、`total_mem_gb`")

    for bs in [1, 4, 8]:
        metrics = metrics_by_bs[bs]
        lines.append("")
        lines.append(f"### bs={bs}")
        lines.append("")
        lines.append(
            "| 方案 | 状态 | vlm_ms/it | flow_ms/it | backward_ms/it | total_s/it | vlm_mem_gb | flow_mem_gb | other_mem_gb | data_mem_gb | total_mem_gb |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for scheme_name in ["B0-main", "B1-current", "A1", "A2", "A3"]:
            run = metrics["schemes"][scheme_name]["runs"][0]
            status = run.get("status")
            if status != "ok":
                lines.append(
                    f"| {scheme_name} | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED |"
                )
                continue
            summary = run.get("summary") or {}
            row = {
                "vlm_ms": seg_time_ms(summary, "vlm_forward"),
                "flow_ms": seg_time_ms(summary, "flow_matching_forward_and_loss"),
                "bw_ms": seg_time_ms(summary, "backward"),
                "sit": summary.get("s_it_median"),
                "vlm_mem": seg_peak_alloc_gb(summary, "vlm_forward"),
                "flow_mem": seg_peak_alloc_gb(summary, "flow_matching_forward_and_loss"),
                "other_mem": seg_other_gb(summary),
                "data_mem": seg_peak_alloc_gb(summary, "data_wait_and_unpack"),
                "total_mem": summary.get("global_peak_allocated_gib"),
            }
            lines.append(
                "| {scheme} | OK | {vlm_ms} | {flow_ms} | {bw_ms} | {sit} | {vlm_mem} | {flow_mem} | {other_mem} | {data_mem} | {total_mem} |".format(
                    scheme=scheme_name,
                    vlm_ms=format_float(row["vlm_ms"], 2),
                    flow_ms=format_float(row["flow_ms"], 2),
                    bw_ms=format_float(row["bw_ms"], 2),
                    sit=format_float(row["sit"], 4),
                    vlm_mem=format_float(row["vlm_mem"], 3),
                    flow_mem=format_float(row["flow_mem"], 3),
                    other_mem=format_float(row["other_mem"], 3),
                    data_mem=format_float(row["data_mem"], 3),
                    total_mem=format_float(row["total_mem"], 3),
                )
            )

    lines.append("")
    lines.append("## 3. 失败项说明（重跑后仍失败）")
    lines.append("")
    any_failed = False
    for bs in [1, 4, 8]:
        metrics = metrics_by_bs[bs]
        for scheme_name in ["B0-main", "B1-current", "A1", "A2", "A3"]:
            run = metrics["schemes"][scheme_name]["runs"][0]
            if run.get("status") == "ok":
                continue
            any_failed = True
            retry = run.get("retry_attempt") or {}
            reason = retry.get("error_summary") or run.get("error") or "Unknown"
            lines.append(f"- bs={bs}, 方案={scheme_name}：{reason}")
    if not any_failed:
        lines.append("- 重跑后无失败项。")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def clean_old_md_reports() -> None:
    for path in REPORTS_DIR.glob("model_ablation_stage2_zh*.md"):
        if path.resolve() != FINAL_REPORT.resolve():
            path.unlink(missing_ok=True)


def try_patch_main_for_bench(current_evo1: Path, main_evo1: Path, env: dict, bench_mod) -> dict:
    result = {
        "attempted": True,
        "applied": False,
        "mode": "fallback_na",
        "reason": "",
        "backup_path": None,
    }
    try:
        cap_before = safe_detect_train_capabilities(bench_mod, main_evo1, env)
        if cap_before.get("bench_output_json"):
            result.update({"applied": True, "mode": "already_supported", "reason": "main already has bench flags"})
            return result
        main_train = main_evo1 / "scripts" / "train.py"
        current_train = current_evo1 / "scripts" / "train.py"
        backup = main_train.with_suffix(".py.bench_backup")
        shutil.copy2(main_train, backup)
        shutil.copy2(current_train, main_train)
        cap_after = safe_detect_train_capabilities(bench_mod, main_evo1, env)
        if cap_after.get("bench_output_json"):
            result.update(
                {
                    "applied": True,
                    "mode": "copied_current_train_py",
                    "reason": "temporary patch enabled bench flags",
                    "backup_path": str(backup),
                }
            )
            return result
        shutil.move(str(backup), str(main_train))
        result["reason"] = "bench flags still absent after patch attempt"
        return result
    except Exception as e:
        result["reason"] = f"patch exception: {e}"
        return result


def restore_main_patch(main_patch_status: dict, main_evo1: Path) -> None:
    backup_path = main_patch_status.get("backup_path")
    if not backup_path:
        return
    backup = Path(backup_path)
    main_train = main_evo1 / "scripts" / "train.py"
    if backup.exists():
        shutil.move(str(backup), str(main_train))


def run_single_retry(
    bench_mod,
    case: dict,
    metrics: dict,
    metrics_path: Path,
    dataset_meta: dict,
    dataset_root: Path,
    env: dict,
    evo1_current: Path,
    evo1_main: Optional[Path],
    capability_current: dict,
    capability_main: dict,
    main_patch_status: dict,
) -> None:
    bs = case["bs"]
    scheme_name = case["scheme"]
    scheme_spec = SCHEME_SPECS[scheme_name]
    run0 = case["run"]
    run_dir = Path(run0["run_dir"]).resolve()
    run_root = run_dir.parents[1]
    configs_dir = run_root / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    run_token = bench_mod.sanitize_filename_token(run_root.name)
    current_manifest_name = f"sample_dataset_current_{run_token}.pkl"
    main_manifest_name = f"sample_dataset_main_{run_token}.pkl"
    current_cfg = configs_dir / "sample_dataset_current.yaml"
    main_cfg = configs_dir / "sample_dataset_main.yaml"
    bench_mod.write_dataset_config(current_cfg, dataset_root, dataset_meta, manifest_name=current_manifest_name)
    bench_mod.write_dataset_config(main_cfg, dataset_root, dataset_meta, manifest_name=main_manifest_name)
    bench_mod.remove_manifest_if_exists(evo1_current, current_manifest_name)
    if evo1_main:
        bench_mod.remove_manifest_if_exists(evo1_main, main_manifest_name)

    # clean run dir to avoid stale artifacts
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    repo_evo1 = evo1_current if scheme_spec.repo_variant == "current" else evo1_main
    if repo_evo1 is None:
        raise RuntimeError(f"main repo not prepared for scheme={scheme_name}")
    capability = capability_current if scheme_spec.repo_variant == "current" else capability_main
    common_supported_flags = set(metrics.get("common_supported_flags", []))

    save_dir = run_dir / "checkpoints"
    cache_dir = run_dir / "cache"
    accelerate_cfg = run_dir / "accelerate_zero2.yaml"
    bench_json = run_dir / "bench.json"
    train_log = run_dir / "train.log"
    ds_config = bench_mod.resolve_deepspeed_config(repo_evo1)
    bench_mod.write_accelerate_config(accelerate_cfg, ds_config)

    if scheme_spec.repo_variant == "current":
        bench_output_json = bench_json
    else:
        bench_output_json = bench_json if main_patch_status.get("applied") and capability.get("bench_output_json") else None

    cmd = bench_mod.build_train_cmd(
        repo_evo1_dir=repo_evo1,
        accelerate_config_path=accelerate_cfg,
        dataset_config_path=current_cfg if scheme_spec.repo_variant == "current" else main_cfg,
        save_dir=save_dir,
        cache_dir=cache_dir,
        scheme=bench_mod.Scheme(scheme_name, scheme_spec.repo_variant, scheme_spec.toggles, scheme_spec.description),
        run_name=f"{scheme_name}_run1",
        steps=int(metrics["config"]["steps"]),
        batch_size=int(metrics["config"]["batch_size"]),
        seed=int(metrics["config"]["seed"]),
        dims=dataset_meta,
        capability=capability,
        common_supported_flags=common_supported_flags,
        bench_output_json=bench_output_json,
        bench_profile_steps=int(metrics["config"]["bench_profiler_steps"]),
        resume_path=metrics["config"].get("resume_path"),
        enable_resume_pretrain=bool(metrics["config"].get("enable_resume_pretrain")),
    )

    kill_ollama_runners()
    print(f"[Retry] bs={bs} scheme={scheme_name} ...")
    append_supervisor_log(f"retry start bs={bs} scheme={scheme_name}")
    rc = -1
    status = "failed"
    summary = None
    err_summary = "retry runtime exception"
    error_text = None
    try:
        rc = bench_mod.run_command(cmd, cwd=repo_evo1, env=env, log_path=train_log)
        fallback = bench_mod.parse_speed_and_memory_from_log(train_log)
        payload = bench_mod.load_bench_json(bench_json) if bench_json.exists() else None
        summary = bench_mod.summarize_bench_payload(payload, fallback_log_metrics=fallback) if rc == 0 else None
        status = "ok" if rc == 0 else "failed"
        err_summary = extract_error_summary(train_log)
        error_text = None if rc == 0 else f"return code {rc}"
    except Exception as e:
        rc = 999
        status = "failed"
        err_summary = f"retry exception: {e}"
        error_text = str(e)
        append_supervisor_log(f"retry exception bs={bs} scheme={scheme_name}: {e}")
    retry_meta = {
        "time": datetime.now().isoformat(),
        "return_code": int(rc),
        "error_summary": err_summary,
        "main_bench_patch": main_patch_status,
    }

    updated = {
        "run_idx": 1,
        "repo_variant": scheme_spec.repo_variant,
        "status": status,
        "return_code": int(rc),
        "error": error_text,
        "run_dir": str(run_dir),
        "train_log": str(train_log),
        "bench_json": str(bench_json) if bench_json.exists() else None,
        "summary": summary,
        "retry_attempt": retry_meta,
        "previous_result": {
            "status": run0.get("status"),
            "return_code": run0.get("return_code"),
            "error": run0.get("error"),
        },
    }
    metrics["schemes"][scheme_name]["runs"][0] = updated
    save_metrics(metrics_path, metrics)

    if rc != 0:
        rep = write_failure_report(train_log, bs, scheme_name, err_summary)
        append_supervisor_log(f"retry failed bs={bs} scheme={scheme_name} rc={rc} report={rep}")
        print(f"[Retry] failed -> {rep}")
    else:
        append_supervisor_log(f"retry success bs={bs} scheme={scheme_name}")
        print(f"[Retry] success bs={bs} scheme={scheme_name}")


def main() -> int:
    bench_mod = load_benchmark_module()
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("WANDB_MODE", "disabled")

    evo1_current = EVO1_DIR.resolve()
    dataset_meta = bench_mod.detect_dataset_meta(Path("/home/zyl5090/Projects/Dataset/sample_dataset"))

    metrics_by_bs: Dict[int, dict] = {}
    metrics_paths: Dict[int, Path] = {}
    failed_cases: List[dict] = []
    main_commit_ref = None
    dataset_root = None
    for bs in [1, 4, 8]:
        path, metrics = load_metrics(bs)
        metrics_by_bs[bs] = metrics
        metrics_paths[bs] = path
        if dataset_root is None:
            dataset_root = Path(metrics["dataset_root"]).resolve()
        if main_commit_ref is None:
            main_commit_ref = metrics["commits"].get("main")
        failed_cases.extend(get_failed_cases(metrics, bs))

    if dataset_root is None:
        raise RuntimeError("dataset_root missing in metrics")

    if not failed_cases:
        print("No failed cases in rerun6, only regenerating unified report.")
        build_unified_report(metrics_by_bs, FINAL_REPORT)
        clean_old_md_reports()
        return 0

    failed_cases.sort(key=lambda x: (x["bs"], x["scheme"]))
    print("Failed cases:", [(c["bs"], c["scheme"]) for c in failed_cases])

    need_main = any(c["repo_variant"] == "main" for c in failed_cases)
    evo1_main = None
    capability_main = {}
    main_patch_status = {
        "attempted": False,
        "applied": False,
        "mode": "fallback_na",
        "reason": "main not required",
    }
    if need_main:
        baseline_ref = main_commit_ref or "origin/main"
        bench_mod.ensure_main_worktree(REPO_ROOT, WORKTREE_MAIN, str(baseline_ref))
        evo1_main = (WORKTREE_MAIN / "Evo_1").resolve()
        bench_mod.patch_main_cache_dir_if_needed(evo1_main, cache_root=RUNS_DIR / "_compat" / "main_cache")
        main_patch_status = try_patch_main_for_bench(evo1_current, evo1_main, env, bench_mod)
        capability_main = safe_detect_train_capabilities(bench_mod, evo1_main, env)

    capability_current = safe_detect_train_capabilities(bench_mod, evo1_current, env)

    try:
        for case in failed_cases:
            bs = case["bs"]
            metrics = metrics_by_bs[bs]
            run_single_retry(
                bench_mod=bench_mod,
                case=case,
                metrics=metrics,
                metrics_path=metrics_paths[bs],
                dataset_meta=dataset_meta,
                dataset_root=dataset_root,
                env=env,
                evo1_current=evo1_current,
                evo1_main=evo1_main,
                capability_current=capability_current,
                capability_main=capability_main,
                main_patch_status=main_patch_status,
            )
            # reload to keep latest state if modified by other logic
            metrics_by_bs[bs] = json.loads(metrics_paths[bs].read_text(encoding="utf-8"))
    finally:
        if evo1_main is not None:
            restore_main_patch(main_patch_status, evo1_main)

    # regenerate final unified report from updated rerun6 metrics
    refreshed = {}
    for bs in [1, 4, 8]:
        refreshed[bs] = json.loads(metrics_paths[bs].read_text(encoding="utf-8"))
    build_unified_report(refreshed, FINAL_REPORT)
    clean_old_md_reports()
    print(f"Unified report written to: {FINAL_REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

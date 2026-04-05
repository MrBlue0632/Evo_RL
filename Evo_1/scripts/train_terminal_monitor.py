#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path


STEP_RE = re.compile(r"\[Step\s+(\d+)\]\s+Loss:\s+([0-9.]+)")
SPEED_RE = re.compile(r"Speed:\s+([0-9.]+)\s+s/it\s+\|\s+([0-9.]+)\s+it/s\s+\|\s+([0-9.]+)\s+samples/s")
MEM_RE = re.compile(r"Memory current:\s+allocated=([0-9.]+)\s+GiB\s+reserved=([0-9.]+)\s+GiB")
CACHE_RE = re.compile(r"Export cached dataset \(indexed_v2\):\s+(\d+)%.*?\|\s+(\d+)/(\d+)")
CKPT_RE = re.compile(r"Saved (?:best )?checkpoint.*step\s+(\d+)")


def tail_text(path: Path, max_bytes: int = 256_000) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - max_bytes))
        return handle.read().decode("utf-8", errors="ignore")


def latest_train_log(run_root: Path) -> Path | None:
    logs = sorted(run_root.glob("checkpoints/stage*/train_log_*.log"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def query_gpu() -> str:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except Exception as exc:
        return f"GPU: unavailable ({exc})"

    lines = []
    for raw in result.stdout.strip().splitlines():
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 6:
            continue
        idx, name, util, mem_used, mem_total, temp = parts
        lines.append(f"GPU{idx} {name} | util {util}% | mem {mem_used}/{mem_total} MiB | temp {temp}C")
    return "\n".join(lines) if lines else "GPU: no devices"


def progress_bar(current: int, total: int, width: int = 32) -> str:
    if total <= 0:
        return "[" + ("-" * width) + "]"
    ratio = max(0.0, min(1.0, current / total))
    filled = int(ratio * width)
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def parse_cache_status(text: str) -> str:
    matches = CACHE_RE.findall(text.replace("\r", "\n"))
    if not matches:
        return "cache: waiting"
    percent, done, total = matches[-1]
    return f"cache: {percent}% ({done}/{total})"


def parse_train_status(text: str) -> dict[str, str]:
    status = {
        "step": "-",
        "loss": "-",
        "speed": "-",
        "mem": "-",
        "checkpoint": "-",
    }
    step_matches = STEP_RE.findall(text)
    if step_matches:
        status["step"], status["loss"] = step_matches[-1]
    speed_matches = SPEED_RE.findall(text)
    if speed_matches:
        sec_per_it, it_per_s, samples_per_s = speed_matches[-1]
        status["speed"] = f"{sec_per_it}s/it | {it_per_s} it/s | {samples_per_s} samples/s"
    mem_matches = MEM_RE.findall(text)
    if mem_matches:
        allocated, reserved = mem_matches[-1]
        status["mem"] = f"{allocated} GiB alloc | {reserved} GiB reserved"
    ckpt_matches = CKPT_RE.findall(text)
    if ckpt_matches:
        status["checkpoint"] = ckpt_matches[-1]
    return status


def last_meaningful_line(text: str) -> str:
    for line in reversed(text.replace("\r", "\n").splitlines()):
        line = line.strip()
        if line:
            return line[:220]
    return "-"


def infer_total_steps(mode: str, train_log: Path | None, stage1_steps: int, stage2_steps: int) -> int:
    if train_log is not None:
        log_str = str(train_log)
        if "/stage1/" in log_str:
            return stage1_steps
        if "/stage2/" in log_str:
            return stage2_steps
    if mode == "stage1":
        return stage1_steps
    if mode in {"stage2", "resume"}:
        return stage2_steps
    return stage1_steps


def render(run_root: Path, launcher_log: Path, pid: int, mode: str, stage1_steps: int, stage2_steps: int) -> str:
    launcher_text = tail_text(launcher_log)
    train_log = latest_train_log(run_root)
    train_text = tail_text(train_log) if train_log else ""
    train_status = parse_train_status(train_text)
    cache_status = parse_cache_status(launcher_text)
    latest_line = last_meaningful_line(train_text or launcher_text)
    phase = "training" if train_status["step"] != "-" else "cache/indexing"
    total_steps = infer_total_steps(mode, train_log, stage1_steps, stage2_steps)
    progress_line = "progress: -"
    if train_status["step"] != "-":
        current_step = int(train_status["step"])
        pct = 100.0 * current_step / max(total_steps, 1)
        progress_line = f"progress: {current_step}/{total_steps} ({pct:.2f}%) {progress_bar(current_step, total_steps)}"

    sections = [
        "Evo1 SO101 Monitor",
        "=" * 72,
        f"PID: {pid} | phase: {phase}",
        cache_status,
        progress_line,
        f"step: {train_status['step']} | loss: {train_status['loss']}",
        f"speed: {train_status['speed']}",
        f"memory: {train_status['mem']} | checkpoint: {train_status['checkpoint']}",
        "-" * 72,
        query_gpu(),
        "-" * 72,
        f"log: {train_log if train_log else '-'}",
        f"launcher: {launcher_log}",
        f"latest: {latest_line}",
    ]
    return "\n".join(sections)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--launcher-log", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--stage1-steps", required=True, type=int)
    parser.add_argument("--stage2-steps", required=True, type=int)
    parser.add_argument("--refresh-sec", type=float, default=1.0)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    launcher_log = Path(args.launcher_log)

    try:
        while process_alive(args.pid):
            sys.stdout.write("\033[H\033[J")
            sys.stdout.write(
                render(
                    run_root,
                    launcher_log,
                    args.pid,
                    args.mode,
                    args.stage1_steps,
                    args.stage2_steps,
                )
                + "\n"
            )
            sys.stdout.flush()
            time.sleep(max(0.2, args.refresh_sec))
    except KeyboardInterrupt:
        return 130

    sys.stdout.write("\033[H\033[J")
    sys.stdout.write(
        render(
            run_root,
            launcher_log,
            args.pid,
            args.mode,
            args.stage1_steps,
            args.stage2_steps,
        )
        + "\n"
    )
    sys.stdout.write("process exited\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

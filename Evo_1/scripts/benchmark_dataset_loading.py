#!/usr/bin/env python3
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from statistics import mean

import yaml

CURRENT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = CURRENT_DIR.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from dataset import build_dataset


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark raw dataset loading versus indexed_v2 cached dataset loading."
    )
    parser.add_argument(
        "--dataset-config-path",
        type=str,
        default=str(PACKAGE_ROOT / "dataset" / "config_so101_put_yellow_on_green.yaml"),
        help="Dataset config YAML. Defaults to the SO101 template.",
    )
    parser.add_argument(
        "--dataset-base",
        type=str,
        default="/home/zyl5090/Projects/Dataset/put_yellow_on_green_lerobotv21",
        help="Optional dataset base directory for SO101-style s0-s9 templates.",
    )
    parser.add_argument("--samples", type=int, default=10, help="Number of samples to fetch per run.")
    parser.add_argument("--repeats", type=int, default=3, help="Number of timing repeats per mode.")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--cache-shard-size-mb", type=int, default=512)
    parser.add_argument(
        "--allow-auto-export",
        action="store_true",
        help="Allow exporting indexed_v2 cache if the manifest is missing.",
    )
    return parser.parse_args()


def maybe_rewrite_config(dataset_config_path: Path, dataset_base: Path | None) -> Path:
    with open(dataset_config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not dataset_base:
        return dataset_config_path

    changed = False
    data_groups = config.get("data_groups", {})
    for datasets in data_groups.values():
        for dataset_key, dataset_item in datasets.items():
            if not isinstance(dataset_item, dict):
                continue
            session_name = dataset_key.rsplit("_", 1)[-1]
            candidate = dataset_base / session_name
            if candidate.exists():
                dataset_item["path"] = str(candidate)
                changed = True

    if not changed:
        return dataset_config_path

    temp_dir = Path(tempfile.mkdtemp(prefix="evo1_dataset_bench_"))
    rewritten_path = temp_dir / dataset_config_path.name
    with open(rewritten_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return rewritten_path


def build_runtime_config(args, dataset_config_path: Path, use_cached_dataset: bool) -> dict:
    return {
        "dataset_type": "lerobot",
        "dataset_config_path": str(dataset_config_path),
        "image_size": args.image_size,
        "horizon": args.horizon,
        "use_augmentation": False,
        "augmentation_mode": "off",
        "augmentation_prob": 0.0,
        "use_cached_dataset": use_cached_dataset,
        "cache_format": "indexed_v2",
        "cache_shard_size_mb": args.cache_shard_size_mb,
        "cache_dir": args.cache_dir,
        "auto_export_cached_dataset": bool(args.allow_auto_export),
        "dataset_num_workers": 0,
        "max_samples_per_file": None,
        "binarize_gripper": False,
    }


def time_dataset_loading(config: dict, samples: int, repeats: int) -> dict:
    build_times = []
    fetch_times = []
    sample_shapes = None

    for _ in range(repeats):
        t0 = time.perf_counter()
        dataset = build_dataset(config)
        build_times.append(time.perf_counter() - t0)

        fetch_count = min(samples, len(dataset))
        t1 = time.perf_counter()
        last_item = None
        for idx in range(fetch_count):
            last_item = dataset[idx]
        fetch_times.append(time.perf_counter() - t1)

        if last_item is not None and sample_shapes is None:
            sample_shapes = {
                "images": list(last_item["images"].shape),
                "state": list(last_item["state"].shape),
                "action": list(last_item["action"].shape),
            }

    effective_samples = min(samples, len(dataset))
    avg_fetch = mean(fetch_times)
    return {
        "dataset_len": len(dataset),
        "effective_samples": effective_samples,
        "avg_build_sec": mean(build_times),
        "avg_fetch_sec": avg_fetch,
        "avg_ms_per_sample": (avg_fetch / max(1, effective_samples)) * 1000.0,
        "sample_shapes": sample_shapes,
    }


def main():
    args = parse_args()
    dataset_config_path = Path(args.dataset_config_path).expanduser().resolve()
    dataset_base = Path(args.dataset_base).expanduser().resolve() if args.dataset_base else None
    runtime_config_path = maybe_rewrite_config(dataset_config_path, dataset_base)

    raw_result = time_dataset_loading(
        build_runtime_config(args, runtime_config_path, use_cached_dataset=False),
        samples=args.samples,
        repeats=args.repeats,
    )
    indexed_result = time_dataset_loading(
        build_runtime_config(args, runtime_config_path, use_cached_dataset=True),
        samples=args.samples,
        repeats=args.repeats,
    )

    summary = {
        "dataset_config_path": str(runtime_config_path),
        "raw": raw_result,
        "indexed_v2": indexed_result,
        "speedup_fetch_only": (
            raw_result["avg_fetch_sec"] / indexed_result["avg_fetch_sec"]
            if indexed_result["avg_fetch_sec"] > 0
            else None
        ),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    raise SystemExit(main())

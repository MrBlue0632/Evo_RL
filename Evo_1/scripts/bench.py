#!/usr/bin/env python3
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import yaml

CURRENT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = CURRENT_DIR.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from dataset import build_dataset
from dataset.cache import export_cached_dataset, resolve_manifest_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark legacy cache vs indexed_v2 cache on a small dataset."
    )
    parser.add_argument(
        "--dataset-config",
        type=str,
        default=str(PACKAGE_ROOT / "dataset" / "sample.yaml"),
    )
    parser.add_argument("--cache-dir", type=str, default=str(PACKAGE_ROOT / ".cache" / "bench"))
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--max-samples-per-file", type=int, default=60)
    parser.add_argument("--cache-shard-size-mb", type=int, default=256)
    parser.add_argument("--cache-image-codec", type=str, default="png", choices=["png", "jpeg"])
    parser.add_argument("--clear-existing", action="store_true")
    return parser.parse_args()


def load_dataset_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_runtime_config(args, cache_format: str, auto_export: bool) -> dict:
    return {
        "dataset_type": "lerobot",
        "dataset_config_path": str(Path(args.dataset_config).expanduser().resolve()),
        "image_size": args.image_size,
        "horizon": args.horizon,
        "use_augmentation": False,
        "augmentation_mode": "off",
        "augmentation_prob": 0.0,
        "use_cached_dataset": True,
        "cache_format": cache_format,
        "cache_shard_size_mb": args.cache_shard_size_mb,
        "cache_image_codec": args.cache_image_codec,
        "cache_dir": str(Path(args.cache_dir).expanduser().resolve()),
        "auto_export_cached_dataset": auto_export,
        "dataset_num_workers": 0,
        "cache_export_workers": 1,
        "cache_export_chunksize": 8,
        "max_samples_per_file": args.max_samples_per_file,
        "binarize_gripper": False,
    }


def measure_fetch(dataset, samples: int) -> dict:
    fetch_count = min(samples, len(dataset))
    start = time.perf_counter()
    last = None
    for idx in range(fetch_count):
        last = dataset[idx]
    seconds = time.perf_counter() - start
    result = {
        "samples": fetch_count,
        "seconds": seconds,
        "ms_per_sample": (seconds / max(1, fetch_count)) * 1000.0,
    }
    if last is not None:
        result["sample_shapes"] = {
            "images": list(last["images"].shape),
            "state": list(last["state"].shape),
            "action": list(last["action"].shape),
        }
    return result


def benchmark_mode(args, dataset_config: dict, cache_format: str) -> dict:
    export_config = build_runtime_config(args, cache_format=cache_format, auto_export=True)
    manifest_path = resolve_manifest_path(export_config, dataset_config)
    export_root = manifest_path.parent

    if args.clear_existing and export_root.exists():
        shutil.rmtree(export_root)

    export_start = time.perf_counter()
    manifest_path = export_cached_dataset(export_config, dataset_config)
    export_seconds = time.perf_counter() - export_start

    load_config = build_runtime_config(args, cache_format=cache_format, auto_export=False)
    build_start = time.perf_counter()
    dataset = build_dataset(load_config)
    build_seconds = time.perf_counter() - build_start
    fetch_info = measure_fetch(dataset, samples=args.samples)

    return {
        "manifest": str(manifest_path),
        "dataset_len": len(dataset),
        "export_seconds": export_seconds,
        "dataset_build_seconds": build_seconds,
        "fetch_seconds": fetch_info["seconds"],
        "fetch_ms_per_sample": fetch_info["ms_per_sample"],
        "sample_shapes": fetch_info.get("sample_shapes"),
    }


def main():
    args = parse_args()
    dataset_config_path = Path(args.dataset_config).expanduser().resolve()
    dataset_config = load_dataset_config(dataset_config_path)

    legacy = benchmark_mode(args, dataset_config, cache_format="legacy")
    indexed = benchmark_mode(args, dataset_config, cache_format="indexed_v2")

    result = {
        "dataset_config": str(dataset_config_path),
        "cache_dir": str(Path(args.cache_dir).expanduser().resolve()),
        "legacy": legacy,
        "indexed_v2": indexed,
        "speedup_fetch_only": (
            legacy["fetch_seconds"] / indexed["fetch_seconds"] if indexed["fetch_seconds"] > 0 else None
        ),
    }
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    raise SystemExit(main())

import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from .lerobot_dataset_pretrain_mp import LeRobotDataset
from .utils import atomic_write_json

logger = logging.getLogger(__name__)
LEGACY_MANIFEST_SCHEMA_VERSION = 1


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _save_images(image_dir: Path, sample_idx: int, images: List[Image.Image]) -> List[str]:
    relative_paths = []
    sample_dir = image_dir / f'{sample_idx:08d}'
    sample_dir.mkdir(parents=True, exist_ok=True)
    for view_idx, image in enumerate(images):
        path = sample_dir / f'view_{view_idx}.jpg'
        image.save(path, format='JPEG', quality=95)
        relative_paths.append(str(path.relative_to(image_dir.parent)))
    return relative_paths


def _build_dataset_for_export(config: Dict[str, Any], dataset_config: Dict[str, Any]) -> LeRobotDataset:
    return LeRobotDataset(
        config=dataset_config,
        image_size=config.get("image_size", 448),
        max_samples_per_file=config.get("max_samples_per_file"),
        action_horizon=config.get("horizon", 50),
        binarize_gripper=config.get("binarize_gripper", False),
        cache_dir=config.get("cache_dir"),
        use_augmentation=False,
        num_cache_workers=config.get("dataset_num_workers"),
        episode_cache_mode="index",
    )


def export_legacy_cached_dataset(config: Dict[str, Any], dataset_config: Dict[str, Any], export_root: Path, export_key: str) -> Path:
    manifest_path = export_root / "manifest.json"
    image_dir = export_root / "media"
    image_dir.mkdir(parents=True, exist_ok=True)
    dataset = _build_dataset_for_export(config, dataset_config)

    samples = []
    for sample_idx in tqdm(range(len(dataset)), desc="Export cached dataset (legacy)"):
        raw_item = dataset._load_raw_item(sample_idx)
        image_paths = _save_images(image_dir, sample_idx, raw_item["frames"])
        samples.append({
            "arm_key": raw_item["arm_key"],
            "dataset_key": raw_item["dataset_key"],
            "prompt": raw_item["prompt"],
            "state": _to_jsonable(raw_item["state"]),
            "action": _to_jsonable(raw_item["action"]),
            "image_paths": image_paths,
        })

    manifest = {
        "schema_version": LEGACY_MANIFEST_SCHEMA_VERSION,
        "export_key": export_key,
        "arm_to_embodiment_id": dataset.arm_to_embodiment_id,
        "arm2stats_dict": dataset.arm2stats_dict,
        "max_action_dim": dataset.max_action_dim,
        "max_state_dim": dataset.max_state_dim,
        "max_views": dataset.max_views,
        "samples": samples,
    }
    atomic_write_json(manifest_path, _to_jsonable(manifest))
    return manifest_path

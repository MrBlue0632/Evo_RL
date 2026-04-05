import io
import json
import logging
import mmap
import multiprocessing as mp
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import InterpolationMode
from tqdm.auto import tqdm

from .cached_dataset import CachedLeRobotDataset
from .lerobot_dataset_pretrain_mp import LeRobotDataset
from .utils import atomic_write_json, dataset_cache_root, fingerprint_payload, normalize_minmax, pad_tensor

logger = logging.getLogger(__name__)

INDEXED_MANIFEST_SCHEMA_VERSION = 2
_EXPORT_SHARED_DATASET = None
_EXPORT_SHARED_IMAGE_CODEC = "jpeg"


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


def _resolve_cache_strategy(config: Dict[str, Any]) -> Tuple[str, str]:
    requested_format = str(config.get("cache_format", "indexed_v2")).lower()
    requested_codec = str(config.get("cache_image_codec", "jpeg")).lower()

    if requested_format == "legacy":
        # Keep CLI compatibility but avoid fragmented per-sample media files.
        effective_format = "indexed_v2"
        effective_codec = "jpeg"
    elif requested_format == "indexed_v2":
        effective_format = "indexed_v2"
        effective_codec = requested_codec
    else:
        raise ValueError(f"Unknown cache_format: {requested_format}")

    if effective_codec not in {"png", "jpeg"}:
        raise ValueError(f"Unsupported cache_image_codec: {effective_codec}")
    return effective_format, effective_codec


def build_export_key(config: Dict[str, Any], dataset_config: Dict[str, Any]) -> str:
    effective_format, effective_codec = _resolve_cache_strategy(config)
    return fingerprint_payload({
        "dataset_config": dataset_config,
        "image_size": config.get("image_size", 448),
        "horizon": config.get("horizon", 50),
        "max_samples_per_file": config.get("max_samples_per_file"),
        "cache_format": effective_format,
        "cache_image_codec": effective_codec,
        "cache_shard_size_mb": int(config.get("cache_shard_size_mb", 512)),
        "cache_schema": 5,
    })


def resolve_manifest_path(config: Dict[str, Any], dataset_config: Dict[str, Any]) -> Path:
    cache_root = dataset_cache_root(config.get("cache_dir"))
    export_key = build_export_key(config, dataset_config)
    return cache_root / "exports" / export_key / "manifest.json"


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


def _encode_image(image: Image.Image, codec: str = "jpeg", quality: int = 95) -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    rgb_image = image.convert("RGB")
    if codec == "png":
        rgb_image.save(buffer, format="PNG")
    elif codec == "jpeg":
        rgb_image.save(buffer, format="JPEG", quality=quality)
    else:
        raise ValueError(f"Unsupported cache_image_codec: {codec}")
    return buffer.getvalue()


def _export_sample_record(sample_idx: int) -> Dict[str, Any]:
    if _EXPORT_SHARED_DATASET is None:
        raise RuntimeError("Shared export dataset is not initialized")

    raw_item = _EXPORT_SHARED_DATASET._load_raw_item(sample_idx)
    encoded_images = [_encode_image(image, codec=_EXPORT_SHARED_IMAGE_CODEC) for image in raw_item["frames"]]
    record = {
        "arm_key": raw_item["arm_key"],
        "dataset_key": raw_item["dataset_key"],
        "prompt": raw_item["prompt"],
        "state": _to_jsonable(raw_item["state"]),
        "action": _to_jsonable(raw_item["action"]),
        "image_codec": _EXPORT_SHARED_IMAGE_CODEC,
    }
    if _EXPORT_SHARED_IMAGE_CODEC == "jpeg":
        record["images_jpeg"] = encoded_images
    else:
        record["images_encoded"] = encoded_images
    return record


class _IndexedShardWriter:
    def __init__(self, export_root: Path, shard_size_mb: int):
        self.export_root = export_root
        self.shard_size_bytes = max(16 * 1024 * 1024, int(shard_size_mb) * 1024 * 1024)
        self.records: List[Dict[str, int]] = []
        self.shard_files: List[str] = []
        self.shard_idx = 0
        self.current_size = 0
        self.file = None
        self._open_shard()

    def _open_shard(self) -> None:
        shard_name = f"data-{self.shard_idx:05d}.bin"
        shard_path = self.export_root / shard_name
        self.file = open(shard_path, "wb")
        self.shard_files.append(shard_name)
        self.current_size = 0

    def _rotate_if_needed(self, payload_size: int) -> None:
        if self.current_size == 0:
            return
        if self.current_size + payload_size <= self.shard_size_bytes:
            return
        self.file.close()
        self.shard_idx += 1
        self._open_shard()

    def add_record(self, record: Dict[str, Any]) -> None:
        payload = pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL)
        self._rotate_if_needed(len(payload))
        offset = self.current_size
        self.file.write(payload)
        self.records.append({
            "shard": self.shard_idx,
            "offset": offset,
            "size": len(payload),
        })
        self.current_size += len(payload)

    def finalize(self) -> Dict[str, Any]:
        self.file.close()
        return {
            "records": self.records,
            "shards": self.shard_files,
        }


def _export_indexed_cached_dataset(config: Dict[str, Any], dataset_config: Dict[str, Any], export_root: Path, export_key: str) -> Path:
    manifest_path = export_root / "manifest.json"
    index_path = export_root / "index.json"
    dataset = _build_dataset_for_export(config, dataset_config)
    writer = _IndexedShardWriter(export_root, shard_size_mb=int(config.get("cache_shard_size_mb", 512)))
    _, image_codec = _resolve_cache_strategy(config)

    export_workers = int(config.get("cache_export_workers", config.get("dataset_num_workers", 0) or 0))
    if export_workers <= 0:
        export_workers = max(1, min(8, os.cpu_count() or 1))
    export_workers = max(1, min(export_workers, os.cpu_count() or export_workers))
    export_chunksize = max(1, int(config.get("cache_export_chunksize", 16)))

    logger.info(
        "Exporting indexed cache with %s worker(s), chunksize=%s, image_codec=%s",
        export_workers,
        export_chunksize,
        image_codec,
    )

    global _EXPORT_SHARED_DATASET, _EXPORT_SHARED_IMAGE_CODEC
    _EXPORT_SHARED_DATASET = dataset
    _EXPORT_SHARED_IMAGE_CODEC = image_codec
    try:
        if export_workers == 1:
            iterator = map(_export_sample_record, range(len(dataset)))
        else:
            mp_ctx = mp.get_context("fork")
            with ProcessPoolExecutor(max_workers=export_workers, mp_context=mp_ctx) as executor:
                iterator = executor.map(
                    _export_sample_record,
                    range(len(dataset)),
                    chunksize=export_chunksize,
                )
                for record in tqdm(iterator, total=len(dataset), desc="Export cached dataset (indexed_v2)"):
                    writer.add_record(record)
                iterator = None

        if iterator is not None:
            for record in tqdm(iterator, total=len(dataset), desc="Export cached dataset (indexed_v2)"):
                writer.add_record(record)
    finally:
        _EXPORT_SHARED_DATASET = None

    index_obj = writer.finalize()
    atomic_write_json(index_path, _to_jsonable({"records": index_obj["records"]}))
    manifest = {
        "schema_version": INDEXED_MANIFEST_SCHEMA_VERSION,
        "format": "indexed_v2",
        "export_key": export_key,
        "arm_to_embodiment_id": dataset.arm_to_embodiment_id,
        "arm2stats_dict": dataset.arm2stats_dict,
        "max_action_dim": dataset.max_action_dim,
        "max_state_dim": dataset.max_state_dim,
        "max_views": dataset.max_views,
        "num_samples": len(index_obj["records"]),
        "image_codec": image_codec,
        "index_file": "index.json",
        "shards": index_obj["shards"],
    }
    atomic_write_json(manifest_path, _to_jsonable(manifest))
    return manifest_path


def export_cached_dataset(config: Dict[str, Any], dataset_config: Dict[str, Any]) -> Path:
    manifest_path = resolve_manifest_path(config, dataset_config)
    if manifest_path.exists():
        logger.info("Reusing cached dataset manifest at %s", manifest_path)
        return manifest_path

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    export_root = manifest_path.parent
    export_key = export_root.name
    effective_format, _ = _resolve_cache_strategy(config)
    if effective_format != "indexed_v2":
        raise ValueError(f"Unsupported effective cache_format: {effective_format}")
    return _export_indexed_cached_dataset(config, dataset_config, export_root, export_key)


class _ShardReader:
    def __init__(self, path: Path):
        self.path = path
        self.file = open(path, "rb")
        self.mm = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)

    def read(self, offset: int, size: int) -> bytes:
        end = offset + size
        if offset < 0 or size <= 0 or end > len(self.mm):
            raise ValueError(f"Invalid read range offset={offset} size={size} for shard={self.path}")
        return self.mm[offset:end]

    def close(self) -> None:
        self.mm.close()
        self.file.close()


class IndexedCacheDataset(Dataset):
    def __init__(
        self,
        manifest_path: Union[str, Path],
        image_size: int = 448,
        use_augmentation: bool = False,
        augmentation_mode: str = "legacy_mix",
        augmentation_prob: float = 0.5,
    ) -> None:
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        with open(self.manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        self._validate_manifest(manifest)

        self.manifest = manifest
        self.root = self.manifest_path.parent
        self.arm_to_embodiment_id = manifest["arm_to_embodiment_id"]
        self.arm2stats_dict = manifest["arm2stats_dict"]
        self.max_action_dim = int(manifest["max_action_dim"])
        self.max_state_dim = int(manifest["max_state_dim"])
        self.max_views = int(manifest["max_views"])
        self.image_size = int(image_size)
        self.use_augmentation = bool(use_augmentation)
        self.augmentation_mode = str(augmentation_mode).lower()
        self.augmentation_prob = min(max(float(augmentation_prob), 0.0), 1.0)
        if self.augmentation_mode not in {"legacy_mix", "always", "off"}:
            raise ValueError(f"Unknown augmentation_mode: {augmentation_mode}")

        index_path = self.root / manifest["index_file"]
        with open(index_path, "r", encoding="utf-8") as handle:
            index_obj = json.load(handle)
        self.records = index_obj["records"]
        if len(self.records) != int(manifest["num_samples"]):
            raise ValueError(
                f"Indexed cache mismatch: manifest num_samples={manifest['num_samples']} "
                f"but index has {len(self.records)} records"
            )

        self.shards = []
        for shard_name in manifest["shards"]:
            shard_path = self.root / shard_name
            if not shard_path.exists():
                raise FileNotFoundError(f"Indexed shard file not found: {shard_path}")
            self.shards.append(_ShardReader(shard_path))

        self.basic_transform = T.Compose([
            T.Resize((self.image_size, self.image_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
        ])
        self.aug_transform = T.Compose([
            T.RandomResizedCrop(self.image_size, scale=(0.95, 1.0), interpolation=InterpolationMode.BICUBIC),
            T.RandomRotation(degrees=(-5, 5), interpolation=InterpolationMode.BICUBIC),
            T.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            T.ToTensor(),
        ])

    def _validate_manifest(self, manifest: Dict[str, Any]) -> None:
        schema_version = int(manifest.get("schema_version", 0))
        if schema_version != INDEXED_MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported indexed manifest schema_version={schema_version}, "
                f"expected {INDEXED_MANIFEST_SCHEMA_VERSION}"
            )
        required_fields = [
            "format",
            "export_key",
            "arm_to_embodiment_id",
            "arm2stats_dict",
            "max_action_dim",
            "max_state_dim",
            "max_views",
            "index_file",
            "shards",
            "num_samples",
        ]
        missing_fields = [field for field in required_fields if field not in manifest]
        if missing_fields:
            raise ValueError(f"Indexed manifest missing required fields: {missing_fields}")
        if manifest["format"] != "indexed_v2":
            raise ValueError(f"Unsupported indexed cache format: {manifest['format']}")

    def _choose_image_transform(self):
        if (not self.use_augmentation) or self.augmentation_mode == "off":
            return self.basic_transform
        if self.augmentation_mode == "always":
            return self.aug_transform
        if torch.rand((), dtype=torch.float32).item() < self.augmentation_prob:
            return self.aug_transform
        return self.basic_transform

    def __len__(self) -> int:
        return len(self.records)

    def _decode_record(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        shard_idx = int(rec["shard"])
        offset = int(rec["offset"])
        size = int(rec["size"])
        if shard_idx < 0 or shard_idx >= len(self.shards):
            raise IndexError(f"Invalid shard index {shard_idx} for sample {idx}")
        raw = self.shards[shard_idx].read(offset, size)
        item = pickle.loads(raw)
        if not isinstance(item, dict):
            raise TypeError(f"Invalid indexed sample type for {idx}: {type(item)!r}")
        return item

    def _load_images(self, encoded_images: List[bytes]) -> Tuple[torch.Tensor, torch.Tensor]:
        transform = self._choose_image_transform()
        images = []
        for image_bytes in encoded_images:
            with Image.open(io.BytesIO(image_bytes)) as image:
                images.append(transform(image.convert("RGB")))
        if len(images) > self.max_views:
            raise ValueError(f"Cached sample has {len(images)} views, exceeds max_views {self.max_views}")

        image_mask = torch.zeros(self.max_views, dtype=torch.bool)
        image_mask[:len(images)] = True
        while len(images) < self.max_views:
            images.append(torch.zeros(3, self.image_size, self.image_size))
        return torch.stack(images), image_mask

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self._decode_record(idx)
        arm_key = sample["arm_key"]
        norm_stats = self.arm2stats_dict[arm_key]

        encoded_images = sample.get("images_jpeg")
        if encoded_images is None:
            encoded_images = sample.get("images_encoded")
        if encoded_images is None:
            raise KeyError("Indexed sample is missing both images_encoded and images_jpeg fields.")

        images, image_mask = self._load_images(encoded_images)
        state = torch.tensor(sample["state"], dtype=torch.float32)
        state_min = torch.tensor(norm_stats["observation.state"]["min"], dtype=torch.float32)
        state_max = torch.tensor(norm_stats["observation.state"]["max"], dtype=torch.float32)
        state = normalize_minmax(state, state_min, state_max)
        state_padded, state_mask = pad_tensor(state, self.max_state_dim)

        action = torch.tensor(np.asarray(sample["action"]), dtype=torch.float32)
        action_min = torch.tensor(norm_stats["action"]["min"], dtype=torch.float32)
        action_max = torch.tensor(norm_stats["action"]["max"], dtype=torch.float32)
        action = normalize_minmax(action, action_min.unsqueeze(0), action_max.unsqueeze(0))
        action_padded, action_mask = pad_tensor(action, self.max_action_dim)

        return {
            "images": images,
            "image_mask": image_mask,
            "prompt": sample.get("prompt") or "",
            "state": state_padded.to(dtype=torch.bfloat16),
            "state_mask": state_mask,
            "action": action_padded.to(dtype=torch.bfloat16),
            "action_mask": action_mask,
            "embodiment_id": torch.tensor(self.arm_to_embodiment_id[arm_key], dtype=torch.long),
            "dataset_key": sample["dataset_key"],
        }

    def __del__(self):
        for shard in getattr(self, "shards", []):
            try:
                shard.close()
            except Exception:
                pass


def build_cached_dataset(config: Dict[str, Any], dataset_config: Dict[str, Any]):
    manifest_path = resolve_manifest_path(config, dataset_config)
    logger.info("Dataset mode=cached export_key=%s", manifest_path.parent.name)
    if not manifest_path.exists():
        if config.get("auto_export_cached_dataset", True):
            manifest_path = export_cached_dataset(config, dataset_config)
        else:
            raise FileNotFoundError(f"Cached dataset manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    schema_version = int(manifest.get("schema_version", 0))
    if schema_version == INDEXED_MANIFEST_SCHEMA_VERSION:
        return IndexedCacheDataset(
            manifest_path,
            image_size=config.get("image_size", 448),
            use_augmentation=config.get("use_augmentation", False),
            augmentation_mode=config.get("augmentation_mode", "legacy_mix"),
            augmentation_prob=float(config.get("augmentation_prob", 0.5)),
        )
    return CachedLeRobotDataset(
        manifest_path,
        image_size=config.get("image_size", 448),
        use_augmentation=config.get("use_augmentation", False),
        augmentation_mode=config.get("augmentation_mode", "legacy_mix"),
        augmentation_prob=float(config.get("augmentation_prob", 0.5)),
    )


# Backward-compatible name for older imports.
IndexedCachedLeRobotDataset = IndexedCacheDataset

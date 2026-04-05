# Dataset Cache Workflow

## 1. Scope
This document describes the unified cache workflow under [cache.py](/home/zyl5090/Projects/Evo_2/Evo_1/dataset/cache.py), including:
- input dataset format
- in-memory processing layout
- on-disk cache layout
- runtime read path

Legacy cache (`cache_format=legacy`) is preserved via [exporter.py](/home/zyl5090/Projects/Evo_2/Evo_1/dataset/exporter.py) and routed through the same cache entrypoint.

## 2. Input Dataset Format
The expected input is LeRobot v2.1 style data:
- `data/chunk-*/episode_*.parquet`
- `videos/chunk-*/<view_key>/episode_*.mp4`
- `meta/episodes.jsonl`, `meta/stats.json`, `meta/tasks.jsonl`

The training code first loads dataset metadata and trajectory windows from `LeRobotDataset`.

## 3. Unified Cache Entry
The unified cache entry is [cache.py](/home/zyl5090/Projects/Evo_2/Evo_1/dataset/cache.py):
- `build_export_key(...)`: creates deterministic cache key from dataset config + training-relevant cache options.
- `resolve_manifest_path(...)`: maps a config to `cache_root/exports/<key>/manifest.json`.
- `export_cached_dataset(...)`: dispatches by `cache_format`.
- `build_cached_dataset(...)`: opens cached dataset by manifest schema.

`build.py` now delegates cached dataset construction to this unified module.

## 4. Legacy Cache Path (Unchanged Behavior)
When `cache_format=legacy`:
- export is handled by [exporter.py](/home/zyl5090/Projects/Evo_2/Evo_1/dataset/exporter.py) via `export_legacy_cached_dataset(...)`.
- per-sample images are materialized under `media/<sample_id>/view_*.jpg`.
- `manifest.json` stores a full `samples` list with `image_paths`, `state`, and `action`.
- runtime read is performed by [cached_dataset.py](/home/zyl5090/Projects/Evo_2/Evo_1/dataset/cached_dataset.py).

This keeps the legacy cache behavior intact while sharing a unified orchestration layer.

## 5. Indexed Cache Path (New Unified Implementation)
When `cache_format=indexed_v2`:
- export and read logic are both implemented in [cache.py](/home/zyl5090/Projects/Evo_2/Evo_1/dataset/cache.py).
- each sample is converted in memory to a compact record:
  - `arm_key`, `dataset_key`, `prompt`
  - `state`, `action`
  - `images_encoded` (PNG/JPEG bytes)
- records are serialized (`pickle`) and appended to shard files:
  - `data-00000.bin`, `data-00001.bin`, ...
- `index.json` stores record locations:
  - `shard`, `offset`, `size`
- `manifest.json` stores metadata:
  - `schema_version=2`, `format=indexed_v2`
  - dims, stats, shard list, sample count

Runtime loading uses memory-mapped shard reads:
- open shard files with `mmap`
- locate bytes via `index.json`
- deserialize one record
- decode image bytes on demand
- normalize + pad state/action tensors for model input

## 6. Storage Layout Summary

### Legacy (`schema_version=1`)
- `manifest.json` (full sample list)
- `media/<sample_id>/view_*.jpg`

### Indexed (`schema_version=2`)
- `manifest.json` (metadata + shard/index references)
- `index.json` (offset table)
- `data-xxxxx.bin` (serialized sample payload shards)

## 7. Runtime Selection Rules
At load time:
- if `manifest.schema_version == 2` -> `IndexedCacheDataset`
- otherwise -> `CachedLeRobotDataset`

This allows old cache artifacts and new cache artifacts to coexist under one loader path.

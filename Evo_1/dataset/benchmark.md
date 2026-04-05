# Cache Benchmark Report

## 1. Test Goal
Compare old cache mode (`legacy`) and new cache mode (`indexed_v2`) on:
- cache build time
- cached dataset init time
- loading first 10 samples

## 2. Sample Dataset Preparation
Source dataset:
- `/home/zyl5090/Projects/Dataset/put_yellow_on_green_lerobotv21` (100 episodes total across `s0`-`s9`)

Prepared sample dataset:
- `/home/zyl5090/Projects/Dataset/sample_dataset`

Method:
- extracted `s0` as the 10-episode sample subset
- copied `data/`, `meta/`, `videos/` into `sample_dataset`

Validation after extraction:
- parquet files: `10`
- video files: `20`
- `meta/episodes.jsonl` lines: `10`

## 3. Benchmark Command
Environment:
- conda env: `Evo1`
- script: [bench.py](/home/zyl5090/Projects/Evo_2/Evo_1/scripts/bench.py)
- config: [sample.yaml](/home/zyl5090/Projects/Evo_2/Evo_1/dataset/sample.yaml)

Command:
```bash
python Evo_1/scripts/bench.py --clear-existing
```

Important test setting:
- `max_samples_per_file=60` (to keep the sample benchmark short and repeatable)
- effective cached training samples in this run: `110`

## 4. Results

### Legacy
- cache manifest: `/home/zyl5090/Projects/Evo_2/Evo_1/.cache/bench/exports/18d9d573b4ba6721/manifest.json`
- cache export time: `1.193 s`
- dataset build time: `0.0106 s`
- first 10-sample fetch time: `0.0648 s`
- fetch latency: `6.48 ms/sample`

### Indexed_v2
- cache manifest: `/home/zyl5090/Projects/Evo_2/Evo_1/.cache/bench/exports/c208319037886a0b/manifest.json`
- cache export time: `8.979 s`
- dataset build time: `0.00084 s`
- first 10-sample fetch time: `0.1220 s`
- fetch latency: `12.20 ms/sample`

### Observed Ratio
- fetch-only ratio (`legacy / indexed_v2`): `0.531`

Interpretation for this specific sample-scale run:
- legacy fetched faster than indexed_v2
- indexed_v2 had faster dataset object init but slower export and per-sample fetch

## 5. Notes
- This is a small-sample benchmark and uses a constrained export setting.
- For larger datasets and different storage/CPU conditions, the relative behavior may change.
- The report is intended to verify both paths are runnable and measurable on the same sample dataset.

# Evo_2 / MrBlue-evo 相对 main 的变更报告（清理后）

## 1. 口径
- 对比基线：`origin/main`
- 本文档只保留当前代码仍然成立的差异，不再包含已回滚或已删除方案。

## 2. 数据集相关结论

### 2.1 目录一致性
`Evo_1/dataset` 当前与 `main` 保持同名文件集合一致：
- `__init__.py`
- `compute_normstats.py`
- `compute_normstats_streaming.py`
- `config.yaml`
- `dataset_process_suite.py`
- `lerobot_dataset_pretrain_mp.py`
- `norm_visualizer.py`

不再保留此前新增的 `build.py`、`cache.py`、`cached_dataset.py`、`indexed_cached_dataset.py`、`preflight.py`、`utils.py`、`cache.md`、`so101.yaml`。

### 2.2 缓存策略（当前）
仅在 [lerobot_dataset_pretrain_mp.py](/home/zyl5090/Projects/Evo_2/Evo_1/dataset/lerobot_dataset_pretrain_mp.py) 做最小改动：
- 主体仍是 `main` 的 `LeRobotDataset` 缓存/加载路径。
- 为减少碎片，将单样本 `*.pkl` 缓存改为分片二进制 + 索引（`*.bin` + `*.index.json`）。
- `__getitem__` 支持按 `{shard_path, offset, size}` 定位读取。
- 旧 manifest（字符串 pkl 路径）会自动重建成分片索引引用。

## 3. 训练与配置相关结论

### 3.1 训练入口
[train.py](/home/zyl5090/Projects/Evo_2/Evo_1/scripts/train.py) 当前直接使用 `LeRobotDataset + DataLoader`，不依赖已删除的数据集构建模块。

### 3.2 参数配置
统一配置脚本为 [trainconfig.py](/home/zyl5090/Projects/Evo_2/Evo_1/scripts/trainconfig.py)（argparse），不使用 `config/train.sh`。

### 3.3 cache_format 约束
当前仅保留 `legacy`：
- [train.py](/home/zyl5090/Projects/Evo_2/Evo_1/scripts/train.py) 中 `--cache_format` 仅允许 `legacy`
- [trainconfig.py](/home/zyl5090/Projects/Evo_2/Evo_1/scripts/trainconfig.py) 默认并限制为 `legacy`

## 4. SO101 配置文件位置
- 模板位于 [so101.yaml](/home/zyl5090/Projects/Evo_2/Evo_1/config/so101.yaml)
- [train_so101.sh](/home/zyl5090/Projects/Evo_2/train_so101.sh) 已改为读取该路径

## 5. 本文档清理说明
已删除以下过时描述：
- `indexed_v2` 独立数据链路
- `dataset/cache.py` 与 `schema_version` 分流
- `dataset/build.py` 的统一构建器叙述
- `config/train.sh` 路径叙述

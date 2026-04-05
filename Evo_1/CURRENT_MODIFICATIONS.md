# Evo-1 当前修改总结（已清理版）

## 1. 现状原则
- `dataset/` 目录文件集合与 `main` 保持一致。
- 不再使用 `indexed_v2` 独立缓存链路。
- 仅在 `main` 的 `LeRobotDataset` 路径上做最小改动，目标是减少缓存碎片文件数量。

## 2. 数据集缓存与加载（当前实现）
涉及文件：
- `dataset/lerobot_dataset_pretrain_mp.py`

当前行为：
- 保留 `main` 的缓存与加载流程（仍由 `LeRobotDataset` 负责）。
- 将“每条样本一个 `*.pkl`”改为“每个 parquet 一个 `*.bin` + `*.index.json`”。
- `manifest` 中记录每条样本的 `{shard_path, offset, size}`，加载时按偏移读取并反序列化。
- 老的字符串路径 manifest 会自动触发一次重建，重建后切换到分片索引引用。

效果：
- 明显减少磁盘碎片化小文件。
- 不改变训练输入结构与归一化逻辑。

## 3. 训练脚本与配置（当前实现）
涉及文件：
- `scripts/train.py`
- `scripts/trainconfig.py`
- `train_so101.sh`

当前行为：
- `train.py` 不依赖已删除的 `dataset/build.py`，直接使用 `LeRobotDataset + DataLoader`。
- `cache_format` 仅保留 `legacy`（不再接受 `indexed_v2`）。
- 训练参数由 `scripts/trainconfig.py`（argparse）统一生成环境变量。
- `train_so101.sh` 从 `scripts/trainconfig.py` 读取默认参数。

## 4. SO101 模板位置
涉及文件：
- `config/so101.yaml`
- `train_so101.sh`

当前行为：
- `so101.yaml` 放在 `config/` 下，避免向 `dataset/` 新增文件。
- `train_so101.sh` 使用 `Evo_1/config/so101.yaml` 作为模板。

## 5. 已清理项
- 已移除文档中的以下失效内容：
  - `indexed_v2` 专用流程说明
  - `dataset/build.py`、`dataset/cache.py`、`dataset/cached_dataset.py`、`dataset/indexed_cached_dataset.py` 相关描述
  - `config/train.sh` 与旧 `scripts/trainconfig.sh` 描述

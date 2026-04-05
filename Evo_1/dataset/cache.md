# 数据集缓存工作流说明

## 1. 说明范围
本文档说明统一缓存模块 [cache.py](/home/zyl5090/Projects/Evo_2/Evo_1/dataset/cache.py) 的工作流程，包含：
- 输入数据格式
- 内存中的处理中间态
- 磁盘上的缓存组织
- 运行时读取路径

当前实现已将两种缓存策略收敛为单一导出实现：
- `cache_format=indexed_v2`：标准路径
- `cache_format=legacy`：兼容别名，内部映射为 `indexed_v2 + jpeg`

这样可以保留旧参数习惯，同时避免 legacy 方案的碎片文件问题。

## 2. 输入数据格式
期望输入为 LeRobot v2.1 风格目录：
- `data/chunk-*/episode_*.parquet`
- `videos/chunk-*/<view_key>/episode_*.mp4`
- `meta/episodes.jsonl`、`meta/stats.json`、`meta/tasks.jsonl`

训练前会由 `LeRobotDataset` 完成元信息解析与轨迹窗口构建。

## 3. 统一缓存入口
统一入口位于 [cache.py](/home/zyl5090/Projects/Evo_2/Evo_1/dataset/cache.py)：
- `build_export_key(...)`：根据数据配置与缓存相关参数计算确定性缓存键。
- `resolve_manifest_path(...)`：将当前配置映射到 `cache_root/exports/<key>/manifest.json`。
- `export_cached_dataset(...)`：统一导出为 `indexed_v2` 分片格式。
- `build_cached_dataset(...)`：按 `manifest.schema_version` 打开对应读取器。

[build.py](/home/zyl5090/Projects/Evo_2/Evo_1/dataset/build.py) 已改为调用该统一模块。

## 4. 统一缓存实现（indexed_v2）
导出与读取均在 [cache.py](/home/zyl5090/Projects/Evo_2/Evo_1/dataset/cache.py) 中实现：
- 每个样本先在内存组装为紧凑记录：
  - `arm_key`、`dataset_key`、`prompt`
  - `state`、`action`
  - `images_jpeg`（默认）或 `images_encoded`（兼容）
- 记录经 `pickle` 序列化后写入分片文件：
  - `data-00000.bin`、`data-00001.bin`...
- `index.json` 记录每条样本在分片中的位置：
  - `shard`、`offset`、`size`
- `manifest.json` 记录元信息：
  - `schema_version=2`、`format=indexed_v2`
  - 维度、统计信息、分片列表、样本数

运行时读取流程：
- 用 `mmap` 打开分片文件
- 通过 `index.json` 定位样本字节区间
- 反序列化单条记录
- 按需解码图片字节（默认 JPEG）
- 归一化并补齐 state/action 张量

## 5. 磁盘布局
### Indexed_v2（`schema_version=2`）
- `manifest.json`（元数据 + 索引引用）
- `index.json`（偏移表）
- `data-xxxxx.bin`（样本载荷分片）

## 6. 运行时选择规则
读取阶段规则如下：
- 若 `manifest.schema_version == 2`，使用 `IndexedCacheDataset`
- 否则使用 `CachedLeRobotDataset`

保留 `CachedLeRobotDataset` 仅用于兼容历史产物，新的导出不会再产生碎片化 `media/*` 目录。

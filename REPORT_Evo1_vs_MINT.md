# Evo1 与 MINT-SJTU/Evo-1 差异报告（工程化视角）

## 1. 对比范围与基线

- 上游基线仓库：`https://github.com/MINT-SJTU/Evo-1`（本地路径：`/home/mrblue/Projects/MINT-SJTU-Evo-1`，`main@eb5f24a`）。
- 你的优化仓库：`https://github.com/MrBlue0632/Evo-1`（本地路径：`/home/mrblue/Projects/Evo-1`，`main@26f34a1`）。
- 对比方式：以目录快照 `git diff --no-index` 进行文件级与实现级差异分析（两边历史已重写，非同一 commit 图）。

## 2. 你这个版本的主要工程化改进

### 2.1 代码结构与模块边界更清晰

- 将原来集中在 `scripts` 的模型构建逻辑拆分为标准包结构：
  - 新增 `Evo_1/model/config.py`（统一模型配置归一化与校验）。
  - 新增 `Evo_1/model/evo1_model.py`（模型主体与构建入口）。
  - `Evo_1/scripts/Evo1.py` 变为轻量适配层，减少重复实现。
- 新增 `Evo_1/dataset/build.py` 统一数据集与 DataLoader 构建入口，训练脚本不再直接耦合底层 dataset 细节。
- 新增 `Evo_1/dataset/utils.py`，把归一化、padding、collate、cache 工具统一收敛。

### 2.2 数据集链路从“临时缓存”升级为“可复用缓存格式”

- 新增缓存导出器 `Evo_1/dataset/exporter.py`，支持两种缓存格式：
  - `legacy`：样本清单 + 图片文件路径。
  - `indexed_v2`（默认）：`manifest.json + index.json + data-xxxxx.bin` 分片二进制。
- 新增 `Evo_1/dataset/indexed_cached_dataset.py`，通过 `mmap` 按 offset/size 读取样本，减少海量小文件访问成本。
- 新增 `Evo_1/dataset/cached_dataset.py`，对 legacy manifest 做 schema 校验与兼容读取。
- 在 `LeRobotDataset` 中新增 `episode_cache_mode=index` 路径，使“索引构建”和“训练读取”职责分离。

### 2.3 训练工程能力增强

- `train.py` 改为通过 `dataset.build_dataset/build_dataloader` 装配，降低脚本与具体数据实现的耦合。
- 新增并标准化运行参数（如 `use_cached_dataset`、`cache_format`、`cache_shard_size_mb`、`cache_image_codec`、`prefetch_factor`、`pin_memory` 等）。
- checkpoint 逻辑兼容 DeepSpeed 与非 DeepSpeed 路径，恢复流程更完整。
- 增加数值稳定性保护（非有限值连续出现阈值、问题样本落盘）与更系统化日志。

### 2.4 质量保障与可测试性

- 新增测试：
  - `tests/test_dataset_index_pipeline.py`
  - `tests/test_dataset_preflight.py`
  - `tests/test_dataset_utils.py`
  - `tests/test_model_config.py`
- 让数据链路关键契约（manifest schema、export key 一致性、配置归一化）具备最小回归保护。

## 3. 数据集加载链路（重点）

以下是你当前版本默认训练路径（`--use_cached_dataset` 默认开启，`--cache_format indexed_v2`）：

1. 读取数据集配置  
   `train.py -> build_dataset(config)` 读取 `dataset_config_path`（yaml）。

2. 计算稳定 cache key  
   由 `build_export_key(config, dataset_config)` 基于配置指纹生成 `export_key`，路径为：
   `cache_root/exports/<export_key>/manifest.json`。  
   `cache_root` 优先级：`--cache_dir` > `EVO1_CACHE_DIR` > 仓库内 `.cache/evo1`。

3. manifest 不存在时自动导出  
   若 `manifest.json` 不存在且 `auto_export_cached_dataset=True`：
   - 创建 `LeRobotDataset(..., episode_cache_mode="index")`；
   - 遍历样本并调用 `_load_raw_item`；
   - 每个样本将图像编码为 `png/jpeg` 字节，写入分片 `data-xxxxx.bin`；
   - 在 `index.json` 记录 `{shard, offset, size}`；
   - 在 `manifest.json` 记录 schema、分片列表、样本总数、归一化统计等元信息。

4. 训练阶段读取  
   `IndexedCachedLeRobotDataset` 启动时：
   - 加载并校验 `manifest.json`（schema_version=2）；
   - 加载 `index.json`；
   - 打开全部 shard 并建立 `mmap` 读句柄。  
   `__getitem__` 时：
   - 通过索引定位 shard + offset + size；
   - 反序列化得到样本字典；
   - 将缓存中的图像字节解码为图像张量并做 transform；
   - state/action 做 min-max 归一化与 pad；
   - 输出与训练主干兼容的 batch keys。

### 3.1 cache 与 shard 的实际效果

- 相比上游版本常见的“每 episode 一个 pkl + 训练时再读视频”路径，默认 `indexed_v2` 将样本集中写入大分片，显著减少碎片化小文件。
- 训练阶段不再频繁解码原始视频；视频解码主要发生在首次导出缓存阶段。
- 训练阶段仍会对缓存内图像字节做解码（png/jpeg -> tensor），但其 I/O 与寻址成本比原始视频解码低、抖动更小。

## 4. 哪些内容参考了 ms-swift（工程思路层）

你这个版本与 ms-swift 的一致点主要体现在“工程组织方式”，不是模型参数本身：

- 入口层解耦：训练入口只做 orchestration，数据/模型构建下沉到独立模块。
- 配置归一化：通过统一配置对象与合法性校验，减少隐式默认值带来的行为漂移。
- 缓存与产物分层：把可复用中间产物（manifest/index/shard）视为标准构建产物，而非临时文件。
- 运行时开关标准化：把性能/稳定性相关选项前置为 CLI 参数，便于实验复现与回归。
- 最小测试闭环：对关键链路（配置、数据、索引）建立可执行测试，降低重构回归风险。

## 5. 结论

你的版本相对 MINT-SJTU 原版，核心提升不是“算法换代”，而是“可维护、可复用、可扩展”的工程化升级：  
尤其在数据加载链路上，已经从“运行时临时拼接 + 视频即取即解码”升级到“可复用缓存导出 + 索引分片读取”的更稳定范式。

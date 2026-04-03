# Merge Report: EVO-1-mine → Evo_2

**日期**: 2026-04-03  
**操作**: 将 `EVO-1-mine` 项目合并至 `Evo_2`  
**合并策略**: 以 EVO-1-mine 为源，Evo_2 为目标；EVO-1-mine 的新增文件全部引入，差异文件以 EVO-1-mine 版本覆盖，Evo_2 独有文件保留不变。

---

## 一、总体变更统计

| 类别 | 数量 |
|------|------|
| 新增文件（来自 EVO-1-mine） | 28 个 |
| 覆盖更新文件（采用 EVO-1-mine 版本） | 9 个 |
| 保留不变（Evo_2 独有文件） | 5 个 |
| 未改动共有文件 | ~397 个 |

---

## 二、新增文件详情

### 2.1 核心模块包初始化

**`Evo_1/__init__.py`**（新增，32 行）

将 `Evo_1` 目录升级为正式 Python 包，统一导出核心接口：

```python
from .model import build_model, EVO1Model, Evo1ModelConfig
from .dataset import build_dataset, build_dataloader, ...
```

意义：外部代码现可通过 `from Evo_1 import ...` 直接导入，无需了解内部目录结构。

---

### 2.2 模型配置系统（全新引入）

**`Evo_1/model/config.py`**（新增，81 行）

引入不可变数据类 `Evo1ModelConfig`，集中管理模型所有超参数：

- `vlm_name`：VLM 模型名称（默认 `OpenGVLab/InternVL3-1B`）
- `embed_dim / hidden_dim`：嵌入/隐层维度
- `per_action_dim / horizon / action_dim`：动作空间参数，并在构建时强制校验 `action_dim == horizon × per_action_dim`
- `finetune_vlm / finetune_action_head`：精细化微调开关
- `embedder_tensor_fastpath / gradient_checkpointing_use_reentrant`：训练效率控制

提供 `from_mapping()` 工厂方法（从 YAML/dict 安全解析）和 `to_dict()` 序列化方法，以及顶层 `merge_normalized_model_config()` 工具函数。

**`Evo_1/model/__init__.py`**（新增，18 行）

导出 `build_model`、`Evo1ModelConfig`、`merge_normalized_model_config` 等公共接口。

---

### 2.3 完整模型封装类

**`Evo_1/model/evo1_model.py`**（新增，145 行）

引入 `EVO1Model` 类，将 VLM 嵌入器（InternVL3）与动作头（FlowMatching）封装为统一推理接口：

- `get_vl_embeddings()`：接受多视角图像列表 + 文本提示，返回视觉-语言融合嵌入
- `predict_action()`：端到端从观测到动作预测
- `load_pretrained()` / `save_checkpoint()`：权重管理

---

### 2.4 数据集管理模块（全新引入）

**`Evo_1/dataset/build.py`**（新增，111 行）

提供 `build_dataset()` 和 `build_dataloader()` 工厂函数，根据 config.yaml 自动构建数据集与 DataLoader，支持多机器人、多数据集混合训练。

**`Evo_1/dataset/cached_dataset.py`**（新增，145 行）

`CachedLeRobotDataset`：将 LeRobot 数据集预加载到内存/磁盘缓存，大幅提升多 epoch 训练的 I/O 效率。

**`Evo_1/dataset/indexed_cached_dataset.py`**（新增，202 行）

`IndexedCachedLeRobotDataset`：在缓存数据集基础上支持按全局索引随机访问，用于多数据集混合采样。

**`Evo_1/dataset/exporter.py`**（新增，227 行）

`export_cached_dataset()`：将 LeRobot 数据集导出为标准化缓存格式（`.pkl`），并写入归一化统计信息（min/max/mean/std）。

**`Evo_1/dataset/preflight.py`**（新增，75 行）

数据集预检工具：在训练开始前验证所有配置路径可访问、视图映射有效、数据格式正确，避免训练中途因数据问题中断。

**`Evo_1/dataset/utils.py`**（新增，78 行）

数据工具函数：

- `collate_batch()`：自定义批次整理函数，处理变长序列和多模态数据
- 图像预处理辅助函数

**`Evo_1/dataset/__init__.py`**（覆盖更新，原为空文件，现 17 行）

导出全部数据集公共接口，Evo_2 原版本为空文件。

---

### 2.5 DeepSpeed 分布式训练配置

**`Evo_1/config/deepspeed/`**（新增目录，4 个文件）

| 文件 | 策略 |
|------|------|
| `zero2.json` | ZeRO Stage 2（梯度分片） |
| `zero2_offload.json` | ZeRO Stage 2 + CPU Offload |
| `zero3.json` | ZeRO Stage 3（参数/梯度/优化器全分片） |
| `zero3_offload.json` | ZeRO Stage 3 + CPU Offload（最大节省显存） |

支持多卡/多节点大模型训练，可根据显存预算选择策略。

---

### 2.6 数据集配置文件

**`Evo_1/dataset/config_lerobotv21_click_alarmclock.yaml`**（新增）

RoboTwin `click_alarmclock` 任务的 LeRobot v2.1 格式数据集配置，包含三视角相机映射。

**`Evo_1/dataset/config_lerobotv21_libero.yaml`**（新增）

LIBERO 系列数据集的 LeRobot v2.1 格式配置模板，涵盖 spatial/object/goal/10 四个子集。

---

### 2.7 训练脚本

**`Evo_1/scripts/train_lerobotv21_pipeline.sh`**（新增）

完整的 LeRobot v2.1 训练流水线脚本：数据导出 → 预检 → 启动 Accelerate 分布式训练，一键运行整个流程。

**`Evo_1/scripts/train_readme_batch16.sh`**（新增）

快速验证训练脚本，batch_size=16，用于 README 示例复现和功能冒烟测试。

**`Evo_1/scripts/check_lerobot_videos.py`**（新增）

视频数据完整性检查工具，验证 LeRobot 数据集中的视频帧是否完整、无损坏。

---

### 2.8 测试套件

**`tests/`**（新增目录，4 个文件）

| 测试文件 | 覆盖范围 |
|----------|----------|
| `test_dataset_index_pipeline.py` | 数据集索引与采样流程 |
| `test_dataset_preflight.py` | 数据预检逻辑 |
| `test_dataset_utils.py` | 数据工具函数（collate 等） |
| `test_model_config.py` | 模型配置解析与校验 |

---

### 2.9 项目文档

| 文件 | 内容 |
|------|------|
| `CHANGE_SUMMARY.md` | 本次改动的快速摘要 |
| `engineering_update_report.md` | 工程更新详细报告 |
| `EVO1_改动分析报告.md` | 中文版改动分析报告 |
| `REPORT_Evo1_vs_MINT.md` | EVO-1 与 MINT 方案对比报告 |
| `Evo_1/CURRENT_MODIFICATIONS.md` | 当前模块修改说明 |

---

## 三、覆盖更新文件详情

### 3.1 `Evo_1/model/action_head/flow_matching.py`

**关键改动：**

| 改动点 | EVO-1-mine（新版） | Evo_2（旧版） |
|--------|-------------------|--------------|
| 权重初始化 | `xavier_uniform_`（稳定初始化） | `randn`（随机初始化） |
| dtype 强制转换 | 有，自动对齐权重 dtype | 无 |
| category_id 处理 | 严格校验长度，抛出有意义异常 | 无校验 |
| 位置编码广播 | `repeat` → 保留 shape 的 view 操作 | 使用 `expand` |
| 配置对象 | 使用 `Evo1ModelConfig`（类型安全） | 使用 `SimpleNamespace`（松散类型） |
| 单步动作投影 | 新增 `single_action_proj`（horizon≤1 特殊处理） | 无此逻辑 |
| 日志 | 结构化 `logger`（logging 模块） | `print` 语句 |

**影响**：权重初始化更稳定，类型安全性提升，边界情况处理更健壮。

---

### 3.2 `Evo_1/model/internvl3/internvl3_embedder.py`

**关键改动：**

| 改动点 | EVO-1-mine（新版） | Evo_2（旧版） |
|--------|-------------------|--------------|
| 长宽比计算 | 独立 `get_target_aspect_ratio()` 函数 + `@lru_cache` 缓存 | 内联计算，无缓存 |
| Flash Attention | 运行时检测，优雅降级并发出警告 | 无检测逻辑 |
| 构造函数参数 | 新增 `enable_gradient_checkpointing`、`enable_tensor_fastpath`、`gradient_checkpointing_use_reentrant` | 仅基础参数 |
| ImageNet 统计 | 预注册为 buffer（`self._mean`、`self._std`），随模型移动到 device | 每次计算 |
| `img_context_token_id` | 构造时缓存 | 无 |
| 导入 | 移除 `torchvision`，使用 `torch.nn.functional` | 依赖 torchvision |

**影响**：推理性能提升（LRU 缓存），显存管理更优（gradient checkpointing），Flash Attention 可选使用。

---

### 3.3 `Evo_1/scripts/Evo1.py`

**关键改动：**

EVO-1-mine 版本包含完整的 `EVO1` 模型类定义（150+ 行），而 Evo_2 版本仅有基础 import 和 sys.path 设置（约 5 行）。

新版 `EVO1` 类提供：
- 基于 `Evo1ModelConfig` 的类型安全构造
- `get_vl_embeddings()` 多视角视觉-语言嵌入接口
- `prepare_state()` 状态预处理（自动处理 list/Tensor 输入）
- 完整的 action_head 初始化与校验逻辑

---

### 3.4 `Evo_1/scripts/train.py`

**关键改动：**

| 改动点 | EVO-1-mine（新版） | Evo_2（旧版） |
|--------|-------------------|--------------|
| 日志系统 | 结构化 `logging` 模块，`logger = getLogger(__name__)` | 直接使用 `print` |
| 随机数种子 | `set_global_seed()`：同时设置 Python/numpy/torch/CUDA | 无此函数 |
| 分布式检测 | `is_distributed_initialized()` + `distributed_mean_scalar()` | 无封装 |
| Tensor 调试 | `summarize_tensor()`：输出 shape/dtype/min/max/mean/is_finite | 无此工具 |
| wandb/swanlab | 延迟导入 + 开关控制（`WANDB_ENABLED`）| 直接 import，无开关 |
| 数据集 | 使用新 `build_dataloader` / `build_dataset` | 使用旧版 `EvoConfig` |
| 配置 | 通过 `Evo1ModelConfig` + `merge_normalized_model_config` | 直接使用 `EvoConfig` |
| sys.path | 自动检测 PACKAGE_ROOT，安全插入 | 硬编码 `os.path.join(.., "..")` |

---

### 3.5 `Evo_1/scripts/Evo1_server.py`

**关键改动：**

`ActionNormalizer` 类重构：

| 改动点 | EVO-1-mine（新版） | Evo_2（旧版） |
|--------|-------------------|--------------|
| 归一化类型 | 支持 `NormalizationType`（bounds/normal/bounds_q99）| 仅 bounds |
| 多 arm/dataset | 支持多 robot key 的 stats，`_get_stats_for()` 按需查找 | 仅支持单 robot key |
| 缓存 | `_cache_stats` 字典缓存已处理的统计信息 | 无缓存 |
| 填充逻辑 | 提取为 `_pad_vector()` 方法，复用 | 内联在 `__init__` 中 |
| 日志 | 增加 `logging` 模块 | 无日志 |

---

### 3.6 `Evo_1/dataset/lerobot_dataset_pretrain_mp.py`

多进程数据预加载优化，具体改动包含归一化统计计算逻辑更新（与新 `NormalizationType` 枚举对齐）。

---

### 3.7 `Evo_1/requirements.txt`

| 改动 | EVO-1-mine | Evo_2 |
|------|-----------|-------|
| transformers 版本 | `==4.39.0`（固定版本） | `>=4.39.0`（宽松约束） |
| einops | `einops`（正确包名） | `einop`（拼写错误） |
| 新增 | — | `accelerator` 包 |
| 文件末尾 | 有换行 | 无换行 |

---

### 3.8 `Evo_1/dataset/config.yaml`

EVO-1-mine 版本为通用模板（包含 MetaWorld 示例配置和详细注释），Evo_2 版本为具体部署配置（激活的 LIBERO 数据集路径 + `process_suite`/`use_delta_action` 等新字段）。合并后使用 EVO-1-mine 的通用模板版本，Evo_2 的具体路径配置请参考保留在 Evo_2 历史中的版本。

---

## 四、Evo_2 独有文件（保留不变）

以下 5 个文件为 Evo_2 开发的新功能，未被覆盖：

| 文件 | 功能 |
|------|------|
| `Evo_1/config.py` | 顶层 `EvoConfig` 配置类（与 EVO-1-mine 的 `Evo1ModelConfig` 并存） |
| `Evo_1/dataset/compute_normstats.py` | 离线计算数据集归一化统计（一次性工具） |
| `Evo_1/dataset/compute_normstats_streaming.py` | 流式计算归一化统计（大数据集适用） |
| `Evo_1/dataset/dataset_process_suite.py` | 多机器人数据处理套件（franka_ee_pose 等） |
| `Evo_1/dataset/norm_visualizer.py` | 归一化统计可视化工具 |

> **注意**：`config.py`（Evo_2）与 `model/config.py`（EVO-1-mine 新增）存在功能重叠，建议后续统一为单一配置类。

---

## 五、合并后目录结构

```
Evo_2/
├── Evo_1/
│   ├── __init__.py                    ★ 新增
│   ├── config/                        ★ 新增
│   │   └── deepspeed/
│   │       ├── zero2.json             ★ 新增
│   │       ├── zero2_offload.json     ★ 新增
│   │       ├── zero3.json             ★ 新增
│   │       └── zero3_offload.json     ★ 新增
│   ├── config.py                      ○ 保留（Evo_2 独有）
│   ├── CURRENT_MODIFICATIONS.md       ★ 新增
│   ├── dataset/
│   │   ├── __init__.py                ↑ 覆盖更新
│   │   ├── build.py                   ★ 新增
│   │   ├── cached_dataset.py          ★ 新增
│   │   ├── compute_normstats.py       ○ 保留（Evo_2 独有）
│   │   ├── compute_normstats_streaming.py  ○ 保留（Evo_2 独有）
│   │   ├── config.yaml                ↑ 覆盖更新
│   │   ├── config_lerobotv21_click_alarmclock.yaml  ★ 新增
│   │   ├── config_lerobotv21_libero.yaml  ★ 新增
│   │   ├── dataset_process_suite.py   ○ 保留（Evo_2 独有）
│   │   ├── exporter.py                ★ 新增
│   │   ├── indexed_cached_dataset.py  ★ 新增
│   │   ├── lerobot_dataset_pretrain_mp.py  ↑ 覆盖更新
│   │   ├── norm_visualizer.py         ○ 保留（Evo_2 独有）
│   │   ├── preflight.py               ★ 新增
│   │   └── utils.py                   ★ 新增
│   ├── model/
│   │   ├── __init__.py                ★ 新增
│   │   ├── config.py                  ★ 新增
│   │   ├── evo1_model.py              ★ 新增
│   │   └── action_head/
│   │       └── flow_matching.py       ↑ 覆盖更新
│   │   └── internvl3/
│   │       └── internvl3_embedder.py  ↑ 覆盖更新
│   ├── requirements.txt               ↑ 覆盖更新
│   └── scripts/
│       ├── check_lerobot_videos.py    ★ 新增
│       ├── Evo1.py                    ↑ 覆盖更新
│       ├── Evo1_server.py             ↑ 覆盖更新
│       ├── train.py                   ↑ 覆盖更新
│       ├── train_lerobotv21_pipeline.sh  ★ 新增
│       └── train_readme_batch16.sh    ★ 新增
├── tests/                             ★ 新增目录
│   ├── test_dataset_index_pipeline.py ★ 新增
│   ├── test_dataset_preflight.py      ★ 新增
│   ├── test_dataset_utils.py          ★ 新增
│   └── test_model_config.py           ★ 新增
├── CHANGE_SUMMARY.md                  ★ 新增
├── engineering_update_report.md       ★ 新增
├── EVO1_改动分析报告.md               ★ 新增
└── REPORT_Evo1_vs_MINT.md             ★ 新增

图例: ★ 新增  ↑ 覆盖更新  ○ 保留（Evo_2 独有）
```

---

## 六、潜在注意事项

1. **配置类冲突**：`Evo_1/config.py`（`EvoConfig`，Evo_2 版）与新增的 `Evo_1/model/config.py`（`Evo1ModelConfig`）功能重叠，`Evo_1/scripts/train.py` 已改为使用后者，但 `Evo_1/scripts/Evo1_server.py` 中仍可能有对旧 `EvoConfig` 的引用，建议统一。

2. **dataset/config.yaml 路径**：合并后使用 EVO-1-mine 的通用模板配置。若需使用 Evo_2 中的具体数据路径（LIBERO 等），请手动将 `Evo_2/Evo_1/dataset/config.yaml` 更新为实际路径。

3. **requirements.txt**：`einop` 拼写错误已修正为 `einops`，建议重新运行 `pip install -r requirements.txt`。

4. **deepspeed 依赖**：新增 `Evo_1/config/deepspeed/` 后，需确认 deepspeed 已安装（`pip install deepspeed`）。

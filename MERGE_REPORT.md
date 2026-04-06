# Evo-1 / Evo_2 合并报告

> 合并日期: 2026-04-04
> 合并方向: Evo-1 (原版) --> Evo_2 (增强版, 主体)

---

## 1. 合并结论

经过完整的文件级 diff 对比，**Evo_2 已经是 Evo-1 的完整超集**。两个代码库中所有共享的 Python 源文件、配置文件、Shell 脚本内容**完全一致（zero diff）**。因此本次合并无需进行代码层面的修改，主要工作集中在：

1. 清理不需要的测试脚本
2. 合并两版 README
3. 新增 SO101 数据集训练配置
4. 编写训练脚本

---

## 2. 文件对比详情

### 2.1 共享文件对比（全部一致）

以下文件在 Evo-1 和 Evo_2 中**内容完全相同**，无需任何修改：

| 模块 | 文件 |
|------|------|
| **模型核心** | `Evo_1/model/evo1_model.py` - EVO1 主模型类 |
| | `Evo_1/model/config.py` - Evo1ModelConfig 配置数据类 |
| | `Evo_1/model/action_head/flow_matching.py` - Flow Matching 动作头 |
| | `Evo_1/model/internvl3/internvl3_embedder.py` - InternVL3 视觉语言嵌入器 |
| **数据集** | `Evo_1/dataset/build.py` - 数据集/数据加载器工厂 |
| | `Evo_1/dataset/utils.py` - 归一化、填充、缓存工具 |
| | `Evo_1/dataset/lerobot_dataset_pretrain_mp.py` - LeRobot v2.1 多进程数据集 |
| | `Evo_1/dataset/cached_dataset.py` - 缓存数据集 (v1) |
| | `Evo_1/dataset/indexed_cached_dataset.py` - 索引缓存数据集 (v2) |
| | `Evo_1/dataset/exporter.py` - 缓存导出工具 |
| | `Evo_1/dataset/preflight.py` - 数据集预检 |
| | `Evo_1/dataset/config.yaml` - 默认数据集配置 |
| **训练/推理** | `Evo_1/scripts/train.py` - 训练主脚本 |
| | `Evo_1/scripts/Evo1_server.py` - WebSocket 推理服务器 |
| | `Evo_1/scripts/Evo1.py` - 兼容推理入口 |
| | `Evo_1/scripts/Evo1_client_xarm6.py` - xArm6 客户端 |
| | `Evo_1/scripts/Evo1_client_aloha.py` - ALOHA 双臂客户端 |
| | `Evo_1/scripts/train_lerobotv21_pipeline.sh` - 训练管线脚本 |
| | `Evo_1/scripts/train_readme_batch16.sh` - batch16 训练脚本 |
| **ALOHA 支持** | `Evo_1/scripts/aloha/constants.py`, `env.py`, `image_tools.py`, `robot_utils.py` |
| **DeepSpeed** | `Evo_1/config/deepspeed/zero2.json`, `zero3.json`, `zero2_offload.json`, `zero3_offload.json` |
| **评测** | `LIBERO_evaluation/libero_client_4tasks.py` |
| | `MetaWorld_evaluation/mt50_evo1_client_prompt.py`, `mt50_order.json`, `tasks.jsonl` |
| **SO100 集成** | `so100_evo1/` 全部文件 |

### 2.2 仅存在于 Evo_2 的额外文件（已保留）

| 文件 | 用途 | 效果 |
|------|------|------|
| `Evo_1/config.py` | 统一的 `EvoConfig` 数据类，包含所有训练超参 | 提供了 argparse 之外的配置管理方式 |
| `Evo_1/dataset/dataset_process_suite.py` | 可插拔数据处理套件（Default, FrankaEEPose, AlohaJointAngle 等） | 支持多种机器人数据格式的统一处理 |
| `Evo_1/dataset/compute_normstats.py` | 归一化统计计算（min, max, mean, std, q01, q99） | 训练前必须步骤，生成 stats.json |
| `Evo_1/dataset/compute_normstats_streaming.py` | 流式归一化统计计算（Welford + reservoir sampling） | 大数据集防 OOM 的替代方案 |
| `Evo_1/dataset/norm_visualizer.py` | 归一化统计可视化工具 | 辅助诊断数据分布问题 |

### 2.3 仅存在于 Evo-1 的文件

**无。** Evo-1 中的所有文件在 Evo_2 中均已存在。

### 2.4 README.md 差异（唯一不同的文件）

| 项目 | Evo-1 (修改前) | Evo_2 (修改前) | 合并后 |
|------|----------------|----------------|--------|
| 语言 | 英文 | 中文 | 中文为主 + 英文学术信息 |
| 论文信息 | 有 (arXiv badges, citation) | 无 | **已添加** |
| 训练指南 | 基础两阶段训练 | 完整四步训练 + LIBERO 微调 | 保留 Evo_2 完整版 |
| SO100 部署 | 有 | 无 | **已添加** |
| 推理说明 | xArm6 示例 | 动作空间转换说明 | 保留 Evo_2 + 补充 |

---

## 3. 本次修改记录

### 3.1 删除测试脚本

**修改前:**
```
Evo_2/
└── tests/
    ├── test_model_config.py        (29 行)
    ├── test_dataset_utils.py       (60 行)
    ├── test_dataset_preflight.py   (53 行)
    └── test_dataset_index_pipeline.py (60 行)
```

**修改后:**
```
Evo_2/
└── (tests/ 目录已删除)
```

**效果:** 按照需求移除了 Evo-1 的测试脚本，减少了不必要的文件。

---

### 3.2 合并 README.md

**修改前 (Evo_2 README 开头):**
```markdown
# Evo-1 LA2VLA

请按照下面的部分进行训练...
```

**修改后 (合并版 README 开头):**
```markdown
# Evo-1: Lightweight Vision-Language-Action Model with Preserved Semantic Alignment [CVPR 2026]

[![Paper](https://img.shields.io/badge/arXiv-Paper-red)](https://arxiv.org/abs/2511.04555)
[![HuggingFace Models](...)
...

> This codebase merges Evo-1 (original) and Evo_2 (enhanced LA2VLA variant) into a unified version.

---

# Evo-1 LA2VLA Training Guide

请按照下面的部分进行训练...
```

**效果:**
- 添加了 Evo-1 的论文标题、arXiv 链接、HuggingFace 模型/数据集链接
- 添加了 BibTeX 引用信息
- 添加了 SO100/SO101 LeRobot 部署说明
- 保留了 Evo_2 的完整中文训练指南
- 新增了合并说明标注

---

### 3.3 新增 SO101 数据集配置

**修改前:** 无此文件

**修改后:** `Evo_1/dataset/config_so101_put_yellow_on_green.yaml`

```yaml
max_action_dim: 6
max_state_dim: 6
max_views: 2

data_groups:
  so101_follower:
    put_yellow_on_green_s0:
      path: /home/mrblue/Projects/Evo/Dataset/put_yellow_on_green_lerobotv21/s0
      view_map:
        image_1: observation.images.front
        image_2: observation.images.wrist
    # ... s1 ~ s9 同结构
```

**效果:**
- 配置了 10 个 session (s0-s9) 共 100 个 episode 的 SO101 数据集
- `max_action_dim=6` / `max_state_dim=6` 精确匹配 SO101 的 6-DOF 关节维度
- `max_views=2` 对应 front + wrist 两个相机视角
- 所有 session 归入同一个 `so101_follower` arm group，共享归一化统计

---

### 3.4 新增训练脚本

**修改前:** 无此文件

**修改后:** `train_so101.sh`

```bash
#!/usr/bin/env bash
# SO101 "Put Yellow on Green" Training Script
# Stage 1: 5000 steps, batch=16, action head only
# Stage 2: 20000 steps, batch=4 x accum=4, full finetune
# Usage: ./train_so101.sh [all|stage1|stage2|resume|validate]
```

**关键训练参数:**

| 参数 | Stage 1 | Stage 2 | 说明 |
|------|---------|---------|------|
| 训练步数 | 5,000 | 20,000 | 单任务小数据集，无需长训练 |
| Batch Size | 16 | 4 | Stage2 VLM 解冻后显存增大 |
| Grad Accumulation | 1 | 4 | 有效 batch = 4 x 4 = 16 |
| VLM 微调 | 否 (frozen) | 是 | 两阶段训练范式 |
| Action Head 微调 | 是 | 是 | 全程训练 |
| State Dim | 6 | 6 | SO101 6-DOF |
| Per Action Dim | 6 | 6 | SO101 6-DOF |
| DeepSpeed | ZeRO-2 | ZeRO-2 | 默认启用 |
| 数据增强 | 开启 | 开启 | legacy_mix 模式 |

**效果:** 提供了一键启动 SO101 数据集训练的脚本，委托给 `train_lerobotv21_pipeline.sh` 统一管线执行。

---

## 4. 合并后的目录结构

```
Evo_2/
├── README.md                          (合并后: 论文信息 + 训练指南)
├── MERGE_REPORT.md                    (本报告)
├── train_so101.sh                     (新增: SO101 训练脚本)
├── CHANGE_SUMMARY.md
├── LICENSE
├── .gitignore
├── Evo_1/
│   ├── __init__.py
│   ├── config.py                      (Evo_2 独有: 统一配置类)
│   ├── ds_config.json
│   ├── requirements.txt
│   ├── model/                         (完整模型: EVO1 + FlowMatching + InternVL3)
│   ├── dataset/
│   │   ├── build.py, utils.py
│   │   ├── lerobot_dataset_pretrain_mp.py
│   │   ├── cached_dataset.py, indexed_cached_dataset.py
│   │   ├── exporter.py, preflight.py
│   │   ├── dataset_process_suite.py   (Evo_2 独有: 可插拔处理套件)
│   │   ├── compute_normstats.py       (Evo_2 独有: 归一化统计)
│   │   ├── compute_normstats_streaming.py
│   │   ├── norm_visualizer.py
│   │   ├── config.yaml                (默认配置)
│   │   └── config_so101_put_yellow_on_green.yaml  (新增: SO101 配置)
│   ├── scripts/
│   │   ├── train.py
│   │   ├── train_lerobotv21_pipeline.sh
│   │   ├── train_readme_batch16.sh
│   │   ├── Evo1_server.py, Evo1.py
│   │   ├── Evo1_client_xarm6.py, Evo1_client_aloha.py
│   │   └── aloha/                     (ALOHA 双臂支持)
│   └── config/deepspeed/              (DeepSpeed 配置集)
├── so100_evo1/                        (SO100/SO101 LeRobot 集成)
├── LIBERO_evaluation/                 (LIBERO 评测)
└── MetaWorld_evaluation/              (MetaWorld 评测)
```

---

## 5. 训练使用说明

### 5.1 计算归一化统计

```bash
cd Evo_2/Evo_1/
python dataset/compute_normstats.py dataset/config_so101_put_yellow_on_green.yaml --action_horizon 50
```

如果 OOM，使用流式版本:
```bash
python dataset/compute_normstats_streaming.py dataset/config_so101_put_yellow_on_green.yaml --action_horizon 50
```

### 5.2 启动训练

```bash
cd Evo_2/

# 完整两阶段训练
./train_so101.sh all

# 仅 Stage 1
./train_so101.sh stage1

# 仅 Stage 2 (需要 Stage 1 的 checkpoint)
./train_so101.sh stage2

# 验证数据集
./train_so101.sh validate

# 恢复中断的训练
RESUME_PATH=/path/to/checkpoint ./train_so101.sh resume
```

### 5.3 自定义参数

```bash
# 多 GPU 训练
NUM_PROCESSES=4 ./train_so101.sh all

# 调整训练步数
STAGE1_STEPS=3000 STAGE2_STEPS=10000 ./train_so101.sh all

# 修改输出目录
RUN_ROOT=/data/runs ./train_so101.sh all

# 关闭 DeepSpeed (单卡小模型)
USE_DEEPSPEED=0 ./train_so101.sh all
```

---

## 6. 总结

| 操作 | 详情 |
|------|------|
| 代码合并 | **无需合并** -- Evo_2 已包含 Evo-1 全部代码且完全一致 |
| 额外功能保留 | Evo_2 的 5 个额外文件全部保留（config.py, 处理套件, 归一化计算, 可视化） |
| 测试脚本 | 已删除 `tests/` 目录（4 个测试文件） |
| README | 合并两版：论文信息 + 完整训练指南 + SO100 部署 |
| 数据集配置 | 新增 `config_so101_put_yellow_on_green.yaml`（10 session, 6-DOF, 2 views） |
| 训练脚本 | 新增 `train_so101.sh`（两阶段训练, 支持多种模式） |

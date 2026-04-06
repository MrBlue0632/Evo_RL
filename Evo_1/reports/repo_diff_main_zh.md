# Evo_2 当前仓库相对 `origin/main` 差异报告（中文）

## 1. 训练入口收敛为 B1-only，并移除消融/bench 入口

### 改动前（`origin/main`）
- 文件：`Evo_1/scripts/train.py`
- 关键位置：
  - 训练阶段统一调用 `model.get_vl_embeddings(...)`：[train.py#L480-L486](origin/main)
  - 参数入口为通用训练参数，未包含 B1/A1/A2/A3 的消融开关：[train.py#L618-L635](origin/main)

### 改动后（当前）
- 文件：`Evo_1/scripts/train.py`
- 关键位置：
  - B1 固定行为：`vlm_batched_forward=True`：[train.py:870](/home/zyl5090/Projects/Evo_2/Evo_1/scripts/train.py:870)
  - CLI 解析后强制固定 B1 三项配置：[train.py:1269-1273](/home/zyl5090/Projects/Evo_2/Evo_1/scripts/train.py:1269)
  - bench 入口禁用（固定为关闭）：[train.py:1274-1275](/home/zyl5090/Projects/Evo_2/Evo_1/scripts/train.py:1274)
  - A1/A2/A3 与 bench 相关 CLI 参数已移除（当前参数区间见 [train.py:1240-1267](/home/zyl5090/Projects/Evo_2/Evo_1/scripts/train.py:1240)）。

### 改动前功能（输入/输出/流程/效果）
- 输入：统一训练 CLI 参数。
- 输出：标准训练日志与 checkpoint。
- 流程：单一训练路径，不区分消融方案。
- 效果：行为稳定，但无法直接承载当前分支的 B1/A 系列消融实验入口。

### 改动后功能（输入/输出/流程/效果）
- 输入：仍为训练 CLI，但不再提供消融/bench 参数入口。
- 输出：标准训练日志与 checkpoint（不再输出 benchmark JSON）。
- 流程：固定走 B1 训练行为（批量 VLM 前向 + fastpath + non-reentrant checkpointing）。
- 效果：实验入口收敛，训练路径单一，便于与主线保持一致并降低维护噪声。

---

## 2. InternVL3 Embedder 增加 B1 相关内存/吞吐路径

### 改动前（`origin/main`）
- 文件：`Evo_1/model/internvl3/internvl3_embedder.py`
- 关键位置：
  - 初始化参数较简，未显式暴露 fastpath/reentrant 开关：[internvl3_embedder.py#L75-L90](origin/main)
  - 仅提供批量融合入口 `get_fused_image_text_embedding_from_tensor_images(...)`：[internvl3_embedder.py#L275-L302](origin/main)

### 改动后（当前）
- 文件：`Evo_1/model/internvl3/internvl3_embedder.py`
- 关键位置：
  - 增加 `enable_tensor_fastpath`、`gradient_checkpointing_use_reentrant` 参数：[internvl3_embedder.py:85-94](/home/zyl5090/Projects/Evo_2/Evo_1/model/internvl3/internvl3_embedder.py:85)
  - gradient checkpointing 配置支持 `use_reentrant` 传递：[internvl3_embedder.py:127-135](/home/zyl5090/Projects/Evo_2/Evo_1/model/internvl3/internvl3_embedder.py:127)
  - 新增显式批量融合实现 `get_fused_image_text_embeddings_batched(...)`：[internvl3_embedder.py:356-420](/home/zyl5090/Projects/Evo_2/Evo_1/model/internvl3/internvl3_embedder.py:356)

### 改动前功能（输入/输出/流程/效果）
- 输入：批量图像、mask、文本提示。
- 输出：融合后的 VLM hidden（CLS 或全序列）。
- 流程：固定路径进行图像特征抽取与语言融合。
- 效果：路径单一，参数控制维度有限。

### 改动后功能（输入/输出/流程/效果）
- 输入：新增 fastpath/reentrant 控制参数，支持更细粒度路径选择。
- 输出：同样输出融合 hidden，但可在训练栈中按 B1 固定配置运行。
- 流程：支持按配置启用张量快速路径与 non-reentrant checkpoint 模式。
- 效果：在 B1 配置下可获得更稳定/一致的训练行为，并为后续优化保留可控点。

---

## 3. Flow Matching 头部增加形状与推理路径约束

### 改动前（`origin/main`）
- 文件：`Evo_1/model/action_head/flow_matching.py`
- 关键位置：
  - 推理路径中 `action_mask` 形状处理较宽松，主要在 `get_action(...)` 中内联处理：[flow_matching.py#L339-L343](origin/main)
  - 时间嵌入与 action token 投影路径实现较固定：[flow_matching.py#L252-L307](origin/main)

### 改动后（当前）
- 文件：`Evo_1/model/action_head/flow_matching.py`
- 关键位置：
  - 增加 `category_id` 与 batch flatten 一致性检查：[flow_matching.py:58-63](/home/zyl5090/Projects/Evo_2/Evo_1/model/action_head/flow_matching.py:58)
  - 推理阶段通过 `_expand_action_mask(...)` 统一并强制 `action_mask` 形状：[flow_matching.py:240-255](/home/zyl5090/Projects/Evo_2/Evo_1/model/action_head/flow_matching.py:240)；调用点见 [flow_matching.py:357-360](/home/zyl5090/Projects/Evo_2/Evo_1/model/action_head/flow_matching.py:357)

### 改动前功能（输入/输出/流程/效果）
- 输入：`fused_tokens/state/action_mask`。
- 输出：预测动作或训练速度场。
- 流程：mask 处理逻辑在推理路径中内联，类别索引一致性校验较弱。
- 效果：在边界 batch/shape 条件下更容易出现隐藏式形状错误。

### 改动后功能（输入/输出/流程/效果）
- 输入：同上，但对 `category_id` 与 `action_mask` 的形状约束更严格。
- 输出：同上。
- 流程：先执行一致性检查，再进入主前向/推理。
- 效果：错误更早暴露，异常定位更直接，减少 silent shape mismatch 风险。

---

## 4. 新增 DeepSpeed 训练预设文件（保留项）

### 改动前（`origin/main`）
- 文件：`Evo_1/config/deepspeed/` 下无以下文件。

### 改动后（当前）
- 新增：
  - [zero2.json](/home/zyl5090/Projects/Evo_2/Evo_1/config/deepspeed/zero2.json)
  - [zero2_offload.json](/home/zyl5090/Projects/Evo_2/Evo_1/config/deepspeed/zero2_offload.json)
  - [zero3.json](/home/zyl5090/Projects/Evo_2/Evo_1/config/deepspeed/zero3.json)
  - [zero3_offload.json](/home/zyl5090/Projects/Evo_2/Evo_1/config/deepspeed/zero3_offload.json)

### 改动前功能（输入/输出/流程/效果）
- 输入：训练时 deepspeed 预设选择范围有限。
- 输出：按既有配置执行。
- 流程：无独立预设目录可供快速切换。
- 效果：显存/吞吐策略切换不够灵活。

### 改动后功能（输入/输出/流程/效果）
- 输入：可按 ZeRO stage 与 offload 组合选择预设。
- 输出：训练可按策略控制显存占用与速度取舍。
- 流程：通过预设 JSON 切换训练策略。
- 效果：在不同显存预算场景下更易落地和复现实验。

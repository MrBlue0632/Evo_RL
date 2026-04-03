# EVO-1-mine 改动分析报告

> 对比基准：`MINT-SJTU-Evo-1`（旧版）vs `EVO-1-mine`（新版）
> 生成日期：2026-03-31

---

## 目录

1. [文件结构变化](#一文件结构变化)
2. [新增改动总览](#二新增改动总览)
3. [Flash Attention 问题分析](#三flash-attention-问题分析)
4. [Gradient Checkpointing 配置](#四gradient-checkpointing-配置)
5. [显存节省原理：为什么从-40g-降到-12-13g](#五显存节省原理为什么从-40g-降到-12-13g)
6. [Vision Token 与 Language Token 的拼接方式](#六vision-token-与-language-token-的拼接方式)
7. [训练速度分析：1.6s/it 是否合理](#七训练速度分析16sit-是否合理)
8. [其他值得关注的改动](#八其他值得关注的改动)

---

## 一、文件结构变化

```
MINT-SJTU-Evo-1/Evo_1/                    EVO-1-mine/Evo_1/
├── dataset/                           ── ├── dataset/
│   └── lerobot_dataset_pretrain_mp.py     │   ├── lerobot_dataset_pretrain_mp.py  [重构]
│                                          │   ├── build.py              [NEW] ← 统一构建入口
│                                          │   ├── cached_dataset.py     [NEW] ← 缓存数据集
│                                          │   ├── indexed_cached_dataset.py [NEW]
│                                          │   ├── exporter.py           [NEW]
│                                          │   ├── preflight.py          [NEW] ← 预校验
│                                          │   └── utils.py              [NEW] ← 共享工具
├── model/                             ── ├── model/
│   ├── action_head/                       │   ├── action_head/
│   │   └── flow_matching.py               │   │   └── flow_matching.py        [增强]
│   └── internvl3/                         │   ├── internvl3/
│       └── internvl3_embedder.py          │   │   └── internvl3_embedder.py   [核心改动]
│                                          │   ├── config.py             [NEW] ← 类型化配置
│                                          │   ├── evo1_model.py         [NEW] ← 模型封装
│                                          │   └── __init__.py           [NEW] ← 懒加载
└── scripts/                           ── └── scripts/
    └── train.py  （598行）                     └── train.py              [重构 → 930行]

                                           tests/                        [NEW]
                                           ├── test_model_config.py
                                           ├── test_dataset_utils.py
                                           ├── test_dataset_index_pipeline.py
                                           └── test_dataset_preflight.py
```

---

## 二、新增改动总览

### 2.1 配置系统升级：从裸 dict 到类型化 dataclass

**旧版**：所有参数通过裸 dict 传递，没有校验，配置写错只能运行时报错。

**新版**（`model/config.py`）：引入 `frozen dataclass`，在构建时自动校验一致性：

```python
@dataclass(frozen=True)
class Evo1ModelConfig:
    vlm_name: str = 'OpenGVLab/InternVL3-1B'
    horizon: int = 16
    per_action_dim: int = 7
    action_dim: int = 112      # 必须 == horizon × per_action_dim
    finetune_vlm: bool = False
    gradient_checkpointing_use_reentrant: bool = False
    ...

# from_mapping() 中自动校验
assert action_dim == horizon * per_action_dim, \
    f"action_dim ({action_dim}) 必须等于 horizon × per_action_dim"
```

这防止了维度不一致 bug（以前只能靠肉眼检查）。

### 2.2 模型封装：factory 函数取代内联构建

**旧版**：模型构建逻辑分散在 `train.py` 中，手动传参。

**新版**（`model/evo1_model.py`）：统一封装为 `build_model()` 工厂函数：

```python
class EVO1(nn.Module):
    def __init__(self, config: dict):
        self.model_config = Evo1ModelConfig.from_mapping(config)
        self.embedder = InternVL3Embedder(
            enable_gradient_checkpointing=self.model_config.finetune_vlm,
            gradient_checkpointing_use_reentrant=self.model_config.gradient_checkpointing_use_reentrant,
        )

def build_model(config: dict) -> EVO1:
    return EVO1(config)
```

### 2.3 数据集缓存系统重构

**旧版**：缓存路径硬编码，stats 文件写入原始数据集目录（污染数据）：

```python
# 旧版硬编码
cache_path = "/home/dell/code/lintao/Evo_1/training_data_cache/"
```

**新版**：路径通过环境变量 + 合理默认值解耦，stats 写入独立缓存目录：

```python
def dataset_cache_root(cache_dir=None) -> Path:
    if cache_dir:
        return Path(cache_dir)
    env_cache = os.environ.get('EVO1_CACHE_DIR')  # 支持环境变量覆盖
    if env_cache:
        return Path(env_cache)
    return repo_root / '.cache' / 'evo1'           # 项目内默认路径
```

同时引入 **原子写入**，防止训练中断导致缓存文件损坏：

```python
def atomic_write_bytes(path: Path, content: bytes) -> None:
    tmp_path = path.with_suffix(path.suffix + '.tmp')
    tmp_path.write_bytes(content)
    tmp_path.replace(path)   # 原子替换，不会出现半损坏文件
```

### 2.4 训练脚本增强（598行 → 930行）

新增功能：
- `dump_numerical_issue()`：NaN/Inf 诊断，自动 dump 问题 batch 的张量统计
- `distributed_mean_scalar()`：分布式训练下 loss 正确聚合
- `grad_accum_steps` 参数：梯度累积支持
- 详细的显存监控日志（window peak / global peak / current）
- swanlab 实验追踪支持

### 2.5 测试基础设施

新增完整的单元测试覆盖：

```python
class Evo1ModelConfigTest(unittest.TestCase):
    def test_normalize_action_dimension_defaults(self):
        config = normalize_model_config({"horizon": 8, "per_action_dim": 6})
        self.assertEqual(config["action_dim"], 48)

    def test_reject_inconsistent_action_dimension(self):
        with self.assertRaises(ValueError):
            Evo1ModelConfig.from_mapping({"horizon": 4, "per_action_dim": 3, "action_dim": 20})
```

---

## 三、Flash Attention 问题分析

### 3.1 旧版的问题

```python
# 旧版 internvl3_embedder.py（第79-86行）
self.model = AutoModel.from_pretrained(
    model_name,
    use_flash_attn=True,   # ← 硬编码 True，不检查是否已安装
    ...
)
```

`use_flash_attn=True` 但 `flash_attn` 包未安装时，有两种风险：
1. **直接崩溃**：某些 InternVL3 版本的 trust_remote_code 会直接 `import flash_attn` → ImportError
2. **静默降级**：参数被忽略，跑的是标准 attention，但没有任何警告——**你以为用了 flash attn，实际没有**

### 3.2 新版的修复

```python
# 新版 internvl3_embedder.py（第100-110行）
def flash_attn_is_available() -> bool:
    try:
        import flash_attn
    except ModuleNotFoundError:
        return False
    return True

use_flash_attn = flash_attn_is_available()
if not use_flash_attn:
    logger.warning("flash_attn is not installed. Falling back to standard attention.")

self.model = AutoModel.from_pretrained(
    model_name,
    use_flash_attn=use_flash_attn,   # ← 动态传入，有明确的警告日志
    ...
)
```

### 3.3 Flash Attention 为什么能提速？

标准 Attention 的瓶颈在内存带宽，而非计算量：

```
标准 Attention（seq=1024）：
  Q × K^T  → 写出 [1024, 1024] attention 矩阵到 HBM（显存）
  softmax  → 从 HBM 读回
  × V      → 结果

  单层单头的 HBM 读写量：
    16 heads × 14 layers × batch_size 16 × 1024×1024 × 2字节 ≈ 7GB I/O
    → 瓶颈在显存带宽，不在 CUDA 核心

Flash Attention（分块 tiling）：
  在 SRAM（片上缓存）中分块完成 softmax + matmul
  → 不需要把 [seq, seq] 矩阵写回 HBM
  → 内存带宽节省 5-10x
  → 实际 wall time 提速约 1.5-2x（seq 越长收益越大）
```

对于 seq=1024，flash attn 的理论提速约 **1.5-2x**。

### 3.4 验证是否生效

```bash
python -c "import flash_attn; print(flash_attn.__version__)"
```

如果报错，说明 flash attn 未安装，需按 README 安装：

```bash
MAX_JOBS=64 pip install -v flash-attn --no-build-isolation
```

---

## 四、Gradient Checkpointing 配置

### 4.1 配置链路

GC **没有单独的开关**，而是跟随 `finetune_vlm` 自动联动：

```
Stage 2 命令：
  --finetune_vlm
       │
       ▼
train.py:
  model = build_model(config)   # config["finetune_vlm"] = True
       │
       ▼
evo1_model.py EVO1.__init__:
  self.embedder = InternVL3Embedder(
      enable_gradient_checkpointing=self.model_config.finetune_vlm,
                                    ↑
                         True → GC 自动开启
  )
       │
       ▼
internvl3_embedder.py _configure_memory_features():
  ├── vision_model.encoder.gradient_checkpointing = True
  ├── language_model.gradient_checkpointing_enable(use_reentrant=False)
  ├── language_model.config.use_cache = False  ← 必须关闭，否则冲突
  └── model.enable_input_require_grads()       ← embedding 层梯度流通
```

### 4.2 `use_reentrant` 两种模式

```
use_reentrant=True（旧版 PyTorch 默认）：
  - 复用计算图，存在副作用限制
  - 不支持某些自定义 autograd 操作
  - 与 AMP / DeepSpeed 有时不兼容

use_reentrant=False（新版默认）：
  - 更干净，无副作用
  - 与 AMP、DeepSpeed 兼容性更好
  - 推荐用法
```

新版通过 argparse 暴露控制（默认 `False`，一般不需要改）：

```bash
# 通常不需要传，默认 False 即可
--no_gradient_checkpointing_use_reentrant   # 显式指定 False（默认）
--gradient_checkpointing_use_reentrant      # 改为 True（一般不用）
```

---

## 五、显存节省原理：为什么从 40G+ 降到 12-13G？

### 5.1 无 GC 时显存构成（Stage 2，batch_size=16）

Stage 2 开启 `finetune_vlm=True`，VLM 全量参与反向传播，需要保存所有中间激活：

```
前向传播时，每一层的激活都必须保存（用于反向计算梯度）：

  Vision Encoder（ViT）：
    输入 48个tile（3视角×16） → 每个 tile 256 patch → [48, 256, hidden_dim]
    多层 ViT attention 的激活全部保留 → 显存占用大

  Language Model（14层 Transformer）：
    输入序列：[16, 1024, hidden_dim]
    每层激活：~16 × 1024 × 896 × 2字节(bf16) ≈ 28MB / 层
    14层合计：~400MB
    attention 中间矩阵等额外开销 → 实际更多

  总体：模型权重 + 优化器状态（Adam，fp32副本）+ 激活 → 40G+
```

### 5.2 GC 开启后的节省机制

```
普通反向传播：
  前向：存所有层激活 ████████████████████ → 高显存
  反向：直接用已存的激活计算梯度

Gradient Checkpointing：
  前向：只存"检查点"层的激活 █   █   █   █ → 低显存
  反向：到达某层时，从最近检查点重新前向计算该层激活
                             ↑
               用 ~30-40% 额外计算换来大量显存节省
```

### 5.3 另一个关键：`use_cache=False`

```python
language_model.config.use_cache = False
```

KV Cache 在推理时有用，但在训练时若意外保持开启，会为序列中每个 token 存储所有层的 K、V 矩阵：

```
KV Cache 显存：
  num_layers × batch × num_heads × seq × head_dim × 2(K+V) × 2字节
  = 14 × 16 × 14 × 1024 × 64 × 2 × 2 字节 ≈ 650MB 额外
```

GC 配置中强制关闭 KV Cache，避免了这部分不必要的显存占用。

### 5.4 显存变化对比

| 组成部分 | 无 GC | 有 GC | 变化 |
|---------|-------|-------|------|
| 模型权重 | ~2-3G | ~2-3G | 不变 |
| 优化器状态（Adam fp32） | ~4-6G | ~4-6G | 不变 |
| Vision 激活 | ~8-12G | ~1-2G | **大幅减少** |
| LM 层激活 | ~10-15G | ~1-2G | **大幅减少** |
| 梯度 | ~2-3G | ~2-3G | 不变 |
| **合计** | **~26-39G** | **~10-14G** | **节省 ~60-70%** |

---

## 六、Vision Token 与 Language Token 的拼接方式

### 6.1 完整流程

```
Step 1：dynamic_preprocess() 将图像切 tile（默认 max_num=1，即 1 个 tile）

Step 2：ViT encode 每个 tile → 256 个 vision token embedding

Step 3：_build_multimodal_prompt() 构建带占位符的文本模板

  "Image-1: <img><IMG_CONTEXT>×256</img>\n"
  "Image-2: <img><IMG_CONTEXT>×256</img>\n"
  "Image-3: <img><IMG_CONTEXT>×256</img>\n"
  "任务指令文本..."

Step 4：tokenizer(prompt, padding='max_length', max_length=1024)
  → 将整段 prompt tokenize，pad/truncate 到恰好 1024 个 token

Step 5：_prepare_and_fuse_embeddings() 注入 ViT 特征
  → 找到所有 <IMG_CONTEXT> 的 token 位置
  → 将对应位置的 text embedding 替换为 ViT embedding

  最终序列（共 1024 个位置）：
  ┌──────────────────────────────────────────────────────────────────┐
  │ <img>[V×256]</img> <img>[V×256]</img> <img>[V×256]</img> text.. │ [PAD]...
  │ ←─── Camera 1 ───→ ←─── Camera 2 ───→ ←─── Camera 3 ───→      │
  │       768 个 vision token                 text + padding         │
  │ ←──────────────────────── 1024 ──────────────────────────────→  │
  └──────────────────────────────────────────────────────────────────┘
```

### 6.2 1024 是对谁的限制？

**1024 是整个多模态序列（vision tokens + text tokens + padding）的总长度限制。**

```
实际分配：
  3 个视角 × 1 tile × 256 tokens = 768 个 vision token
  剩余 256 个位置 = 文本指令 + [PAD]

  若任务描述较长（> 256 tokens），文本会被截断（代码第252行有警告日志）
```

这意味着文本指令的有效长度实际上非常有限（~200 个 token 左右），如果任务描述非常复杂，可能会被裁剪。

### 6.3 关于 tile 数量

代码中 `dynamic_preprocess` 的默认参数 `max_num=1`，因此**每张图始终只有 1 个 tile = 256 个 vision token**，不会随图像分辨率或宽高比变化。

`enable_tensor_fastpath` 的作用仅是跳过 PIL 格式转换（省一点 CPU 时间），token 数量不变。

---

## 七、训练速度分析：1.6s/it 是否合理？

### 7.1 Stage 2 每个 step 的计算量

```
batch_size=16，3路视角，seq=1024：

  Vision 部分：
    48次 ViT encode（3视角 × 16）
    每次：[1, 256, hidden_dim] 通过多层 ViT attention

  Language 部分（有 GC，前向跑 ~1.3x）：
    [16, 1024, 896] × 14层 transformer
    有 flash attn：attention 计算加速 ~1.5-2x

  Action Head：
    8层 transformer，计算量相对较小
```

### 7.2 参考基准

| 配置 | 预期 s/it（单卡 A100 80G）|
|------|--------------------------|
| 有 GC，有 Flash Attn | ~0.8-1.2 s/it |
| 有 GC，无 Flash Attn | ~1.2-1.8 s/it |
| 无 GC，有 Flash Attn | OOM（batch_size=16） |

**1.6s/it 处于"有 GC 但 Flash Attn 可能未生效"的区间。**

### 7.3 排查建议

**Step 1：确认 flash_attn 是否安装**
```bash
python -c "import flash_attn; print(flash_attn.__version__)"
```

**Step 2：确认 GPU 利用率是否稳定**
```bash
watch -n 1 nvidia-smi
```
若 GPU 利用率频繁掉到 0%，说明 DataLoader 是瓶颈（视频解码在 `__getitem__` 中每步发生）。

**Step 3：DataLoader 调优**
```yaml
# config.yaml
num_workers: 8       # 视频解码是 CPU 密集，多 worker 并行
pin_memory: true
persistent_workers: true
```

---

## 八、其他值得关注的改动

### 8.1 Dataset 缓存说明（pkl 缓存的真实作用）

> 容易误解：pkl 缓存**不缓存解码后的视频帧**，只缓存元数据。

```python
# pkl 里存储的内容：
episode = {
    'arm_key': ...,
    'video_paths': video_paths,  # ← 只是路径字符串
    'timestamp': ...,            # ← 只是时间戳
    'state': ...,
    'action': [...],
}

# __getitem__ 仍然每次调用视频解码：
frames = self._load_video_frame(item.get('video_paths', {}), item.get('timestamp'))
```

pkl 缓存的真实收益：
- **节省 `__init__` 的启动时间**（跳过 parquet 文件解析，加速模型开始训练）
- **跳过 stats 重复计算**

若要加速训练中的每步数据加载，需使用 `cached_dataset.py`（独立类，可能缓存解码后的帧）。

### 8.2 LM 只用前 14 层

```python
# internvl3_embedder.py（新旧版本均有）
layers = layers[:14]
```

InternVL3-1B 的 LM backbone（Qwen2.5-0.5B）完整有 24 层，此处截取前 14 层 + 将 `lm_head` 替换为 `Identity`。取最后一层 hidden state（而非完整语言模型输出）作为多模态 embedding。这是对原始 VLM 的有意裁剪，在保留语义能力的同时减少计算量。

### 8.3 `img_context_token_id` 的初始化位置变化

| 版本 | 初始化位置 |
|------|-----------|
| 旧版 | `_build_multimodal_prompt()` 内部，**每次调用都重新查一次** |
| 新版 | `__init__` 中一次性初始化（第99行） |

这是一个小的性能改进：tokenizer 的 `convert_tokens_to_ids` 调用从 per-step 变为 per-init。

### 8.4 `image_mask` 的语义

`image_mask` 是 bool tensor，标记哪些视角有实际图像（True=有效）。对于无效视角，在 attention_mask 中将对应的 vision token 位置置为 0，使其不参与注意力计算：

```python
if not image_mask[i]:
    attention_mask[0, start_idx:end_idx] = 0
```

这允许用不同数量视角的数据混合训练（如有些数据只有 2 个视角）。

---

## 总结

| 改动维度 | 旧版 | 新版 | 收益 |
|---------|------|------|------|
| 配置管理 | 裸 dict，无校验 | frozen dataclass，自动验证 | 减少配置 bug |
| Flash Attention | 硬编码 True，可能静默失效 | 动态检测，有明确警告 | 稳定性 |
| Gradient Checkpointing | 手动配置，无封装 | 跟随 finetune_vlm 自动联动 | 易用性 |
| 显存（Stage 2 BS=16） | 40G+ | 12-13G | 节省 ~65% |
| 缓存路径 | 硬编码绝对路径 | 环境变量 + 项目内默认 | 跨机器可移植 |
| 数值稳定性 | 静默跳过异常 batch | NaN/Inf 自动 dump 诊断 | 调试效率 |
| 测试覆盖 | 无 | 完整单元测试 | 可维护性 |
| 代码行数 | train.py 598行 | train.py 930行 | 功能更完整 |

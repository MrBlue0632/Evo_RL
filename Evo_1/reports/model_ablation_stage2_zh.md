# Stage2 失败项重跑后统一报告（中文）

- 生成时间：2026-04-06T14:36:05.932441
- 数据来源：`model_ablation_stage2_metrics_bs{1,4,8}_rerun6.json`（失败项已按单次重跑覆盖更新）

## 1. 方案参数差异

| 方案 | 分支 | 参数差异 |
|---|---|---|
| B0-main | main | 无（main 基线） |
| B1-current | current | vlm_batched_forward=1, embedder_tensor_fastpath=1, gradient_checkpointing_use_reentrant=0 |
| A1 | current | vlm_batched_forward=0, embedder_tensor_fastpath=1, gradient_checkpointing_use_reentrant=0 |
| A2 | current | vlm_batched_forward=1, embedder_tensor_fastpath=0, gradient_checkpointing_use_reentrant=0 |
| A3 | current | vlm_batched_forward=1, embedder_tensor_fastpath=1, gradient_checkpointing_use_reentrant=1 |

## 2. 各 batch size 下的统一指标（9项）

字段说明：
- 时间4项：`vlm_ms/it`、`flow_ms/it`、`backward_ms/it`、`total_s/it`
- 显存5项(GB)：`vlm_mem_gb`、`flow_mem_gb`、`other_mem_gb(Backward+Optimizer)`、`data_mem_gb`、`total_mem_gb`

### bs=1

| 方案 | 状态 | vlm_ms/it | flow_ms/it | backward_ms/it | total_s/it | vlm_mem_gb | flow_mem_gb | other_mem_gb | data_mem_gb | total_mem_gb |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0-main | OK | N/A | N/A | N/A | 0.1420 | N/A | N/A | N/A | N/A | N/A |
| B1-current | OK | 31.96 | 3.49 | 147.78 | 0.1815 | 0.017 | 0.003 | 0.808 | 0.000 | 17.326 |
| A1 | OK | 32.82 | 3.45 | 147.82 | 0.1821 | 0.017 | 0.003 | 0.808 | 0.000 | 17.327 |
| A2 | OK | 37.47 | 3.50 | 147.89 | 0.1870 | 0.017 | 0.003 | 0.808 | 0.000 | 17.326 |
| A3 | OK | 28.33 | 3.34 | 144.46 | 0.1727 | 0.017 | 0.003 | 0.808 | 0.000 | 17.326 |

### bs=4

| 方案 | 状态 | vlm_ms/it | flow_ms/it | backward_ms/it | total_s/it | vlm_mem_gb | flow_mem_gb | other_mem_gb | data_mem_gb | total_mem_gb |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0-main | OK | N/A | N/A | N/A | 0.2567 | N/A | N/A | N/A | N/A | N/A |
| B1-current | OK | 79.31 | 4.19 | 249.07 | 0.3301 | 0.069 | 0.017 | 0.740 | 0.000 | 17.344 |
| A1 | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED |
| A2 | OK | 102.05 | 4.07 | 248.25 | 0.3494 | 0.069 | 0.017 | 0.740 | 0.000 | 17.344 |
| A3 | OK | 77.22 | 4.19 | 250.24 | 0.3297 | 0.069 | 0.017 | 0.740 | 0.000 | 17.344 |

### bs=8

| 方案 | 状态 | vlm_ms/it | flow_ms/it | backward_ms/it | total_s/it | vlm_mem_gb | flow_mem_gb | other_mem_gb | data_mem_gb | total_mem_gb |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0-main | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED |
| B1-current | OK | 193.13 | 4.94 | 407.60 | 0.5572 | 0.138 | 0.034 | 0.651 | 0.000 | 17.369 |
| A1 | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED | FAILED |
| A2 | OK | 239.97 | 4.92 | 408.33 | 0.5975 | 0.138 | 0.034 | 0.651 | 0.000 | 17.369 |
| A3 | OK | 150.99 | 4.89 | 412.81 | 0.5611 | 0.138 | 0.034 | 0.651 | 0.000 | 17.369 |

## 3. 失败项说明（重跑后仍失败）

- bs=4, 方案=A1：raise ChildFailedError( | torch.distributed.elastic.multiprocessing.errors.ChildFailedError: | traceback : Signal 11 (SIGSEGV) received by PID 1765071
- bs=8, 方案=B0-main：CUDA out of memory. Tried to allocate 76.00 MiB. GPU 0 has a total capacity of 31.36 GiB of which 58.94 MiB is free. Including non-PyTorch memory, this process has 30.99 GiB memory in use. Of the allocated memory 29.37 GiB is allocated by PyTorch, and 94.15 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables) | raise ChildFailedError( | torch.distributed.elastic.multiprocessing.errors.ChildFailedError:
- bs=8, 方案=A1：raise ChildFailedError( | torch.distributed.elastic.multiprocessing.errors.ChildFailedError: | traceback : Signal 11 (SIGSEGV) received by PID 1770587

## 4. 方案参数设置含义

- `vlm_batched_forward`
  - 含义：控制 VLM 前向是“整批一次计算”还是“逐样本循环计算”。
  - `1`：整批前向，通常吞吐更高。
  - `0`：逐样本前向，通常更慢，且在当前训练栈下更易触发反向路径不稳定。
- `embedder_tensor_fastpath`
  - 含义：控制 Embedder 是否使用张量快速路径（减少中间转换与额外开销）。
  - `1`：启用快速路径，通常可降低前向开销。
  - `0`：关闭快速路径，回退到更通用实现。
- `gradient_checkpointing_use_reentrant`
  - 含义：控制梯度检查点的实现模式。
  - `0`：non-reentrant（当前 B1 默认）。
  - `1`：reentrant，用于对比不同 checkpoint 行为对稳定性与性能的影响。

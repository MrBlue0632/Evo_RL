# Evo_2 -> Evo-RL 合并报告（2026-04-06）

## 1. 背景与目标
- 目标仓库：`JAVAdcc/Evo-RL` 分支 `codex/evo1-lerobot-port`
- 来源仓库：本地 `Evo_2` 分支 `MrBlue-evo`
- 目标：在尽量不破坏 Evo-RL 原有结构的前提下，将 Evo_2 内容并入并验证可运行性

## 2. 合并方式
- 在新目录克隆目标分支：`/home/zyl5090/Projects/Evo-RL-codex-port`
- 添加来源 remote：`evo2 -> /home/zyl5090/Projects/Evo_2`
- 执行合并：`git merge --allow-unrelated-histories evo2/MrBlue-evo`
- 合并提交：`50e5a595fa732681b6e443e07fe9e857bef2a5dc`

## 3. 结构保护策略
为减少对 Evo-RL 主结构的破坏，采用如下策略：
- 根目录冲突文件 `.gitignore`、`LICENSE`、`README.md` 统一保留 Evo-RL 分支版本（即 merge 时采用 `ours`）。
- Evo_2 主要内容以“新增目录/文件”方式并入，避免覆盖 Evo-RL 的既有 `src/`、`tests/`、`docs/`、`examples/` 等核心目录结构。
- 因此本次合并是“增量并入”而非“重写主干结构”。

## 4. 实际改动概览
主要新增内容来自 Evo_2：
- `Evo_1/**`
- `LIBERO_evaluation/**`
- `MetaWorld_evaluation/**`
- `so100_evo1/**`
- `readme_pics/**`
- `deepspeed_setup_example.txt`

未主动改写 Evo-RL 主干关键目录结构：
- `src/lerobot/**`
- `tests/**`
- `docs/**`
- `examples/**`

> 说明：`so100_evo1/lerobot-main/` 是新增的“嵌套副本目录”，不会直接替换根级 `src/` 与 `tests/`。

## 5. 测试验证（在 conda 环境 `Evo1`）
为避免系统外部 pytest 插件污染，测试时使用：`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`

执行并通过：
1. `conda run -n Evo1 python -m pytest -q tests/utils/test_random_utils.py tests/optim/test_optimizers.py`
- 结果：`19 passed`

2. `conda run -n Evo1 python -m pytest -q tests/test_available.py`
- 结果：`2 passed, 3 skipped, 1 warning`

## 6. 影响评估
正向效果：
- Evo_2 的训练/评估/脚本资产被完整并入，可在 Evo-RL 分支下统一管理。
- Evo-RL 原有主干结构保持稳定，降低对既有 CI 和开发流程的冲击。

潜在影响：
- 仓库体积显著增大（新增大量脚本、文档与媒体文件）。
- 出现“嵌套 lerobot 副本”（`so100_evo1/lerobot-main`），后续需明确其定位（参考代码、迁移中间态或长期保留）。
- 根 README/License 保持 Evo-RL 版本，因此 Evo_2 的项目说明未在根文档直接呈现。

## 7. 后续建议
- 若希望进一步“结构更干净”，建议把 `so100_evo1/lerobot-main` 中的有效差异提炼为补丁，逐步回灌到根级 `src/lerobot`，避免长期双份代码。
- 按模块补充更大范围测试（如 `tests/policies`、`tests/datasets`）以覆盖并入内容的真实兼容性。

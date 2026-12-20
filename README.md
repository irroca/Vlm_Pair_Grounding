# 视觉语言模型应该何时“再看一眼”？

**基于 Qwen3-VL-4B-Instruct 的尺度感知主动放大与反事实 GRPO 空间定位（V2.2）**

[技术报告](docs/REPORT.md) · [面试与答辩手册](docs/INTERVIEW_QA.md) · [复现手册](docs/post-training.md) · [架构图 PDF](figures/architecture.pdf) · [实验数据](results/)

## 一、项目简介

本项目研究视觉语言模型（VLM）在空间定位与关系推理中的三类可靠性问题：**框与答案不一致**、**面对错误坐标提示时的盲目迎合**、以及**小目标或高分辨率场景下的感知失真**。

我们在 `Qwen3-VL-4B-Instruct` 上构建了两阶段后训练方案：先用尺度感知双路径监督微调（SFT）同时示范“直接回答”和“请求一次局部放大”，再通过多轮群体相对策略优化（GRPO）联合奖励格式、定位、答案与预测框–答几何一致性，并对第二次观察施加小额成本惩罚。

在 **10,803 道评测题**（3,405 个源图簇）上，主动放大策略 `grpo_active` 达到 **82.6%** 准确率，较同样具备放大能力的 SFT 起点（**81.4%**）提升 **+1.14 pp**（95% 源图分簇配对 bootstrap CI **`[+0.81, +1.47]`**，`214` 救回 / `91` 退步）；在最难的留出镜像错误提示子集 `diagnostic-heldout/mirror`（384 题）上提升 **+7.03 pp**（`68.5% → 75.5%`，`[+3.91, +10.16]`，`32 / 5`），错提示跟从率由 `31.2%` 降至 `24.5%`。

## 二、主线实验结果

以下均为准确率（%），加粗为该行最高值。`Overall` 汇总全部 12 份评测清单（含验证集），`Held-out diagnostic` 包含 clean / swap / mirror 三类探针。

| 评测集 | 题数 | base | heuristic | highres | lang_r8 | sft | grpo_single | grpo_active |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RefCOCO val | 1,000 | 26.3 | 26.3 | 27.0 | 91.5 | 91.7 | 87.2 | **92.6** |
| RefCOCO testA | 1,000 | 25.0 | 25.0 | 24.9 | 92.4 | 92.8 | 85.9 | **93.1** |
| RefCOCO testB | 1,000 | 26.5 | 26.5 | 27.1 | **90.6** | 90.2 | 86.5 | 90.1 |
| RefCOCO+ testA | 1,000 | 20.7 | 20.7 | 19.9 | 89.6 | **89.9** | 84.2 | **89.9** |
| RefCOCO+ testB | 1,000 | 20.8 | 20.8 | 20.6 | **83.0** | 80.4 | 76.2 | 80.9 |
| Diagnostic val | 1,536 | 0.1 | 0.1 | 0.1 | 79.2 | 78.8 | 69.7 | **82.1** |
| Held-out diagnostic | 1,152 | 0.3 | 0.3 | 0.1 | 82.8 | 81.9 | 72.9 | **85.2** |
| CV-Bench 3D | 1,200 | 7.1 | 7.1 | 5.2 | **88.5** | 86.9 | 65.0 | 87.2 |
| BLINK Relative Depth | 124 | 8.9 | 8.9 | 9.7 | 81.5 | 85.5 | **87.1** | 84.7 |
| V* | 191 | 47.1 | 47.1 | **62.3** | 59.7 | 57.6 | 59.7 | 60.7 |
| HR-4K | 800 | 51.6 | 51.6 | 60.8 | **63.4** | 62.5 | 59.5 | 63.1 |
| HR-8K | 800 | 40.9 | 40.9 | 54.6 | **57.8** | 54.5 | 51.9 | 55.1 |
| **Overall** | 10,803 | 19.7 | 19.7 | 21.4 | 82.3 | 81.4 | 74.1 | **82.6** |

关键配对差值（5,000 次按 `(split, image_id)` 分簇重采样，详见 [pairwise_comparisons.json](results/pairwise_comparisons.json)）：

| 对比组 | 切片 | 题数 | Δ (pp) | 95% CI (pp) | 救回 / 退步 |
| --- | --- | ---: | ---: | ---: | ---: |
| `grpo_active − sft` | `all` | 10,803 | +1.14 | [+0.81, +1.47] | 214 / 91 |
| `grpo_active − sft` | `diagnostic-heldout/mirror` | 384 | +7.03 | [+3.91, +10.16] | 32 / 5 |
| `grpo_active − sft` | `vstar` | 191 | +3.14 | [+0.52, +6.28] | 7 / 1 |
| `grpo_active − grpo_single` | `all` | 10,803 | +8.49 | [+7.60, +9.37] | 1,366 / 449 |
| `sft − lang_r8` | `all` | 10,803 | -0.82 | [-1.50, -0.14] | 508 / 597 |
| `grpo_active − lang_r8` | `all` | 10,803 | +0.31 | [-0.34, +1.02] | 544 / 510 |

> **关键权衡说明**：禁用放大动作的单轮 RL（`grpo_single`）较 SFT 下跌 **7.35 pp**，框–答一致率从 `92.0%` 跌至 `79.0%`；纯语言 LoRA（`lang_r8`）达到 `82.3%`，`grpo_active` 对其总体领先区间跨零；且评测脚本中 RL 适配器尚未合并，标准计时子集平均耗时高于已合并的 `sft`（`5,372 ms` vs `2,954 ms`，调用次数与 token 预算相同）。完整消融与诊断见 [技术报告附录](docs/REPORT.md#附录)。

## 三、核心方法

- **双路径主动放大与全图坐标回映**：明确易判的单目标直接作答；小目标、同类干扰、高分辨率或反事实探针触发一次宽高比保持裁剪（长边 512 px），第二轮同时接收原图与局部图，始终直接输出原图归一化框坐标。详见 [architecture.pdf](figures/architecture.pdf)。
- **高清拼接与反事实训练课程**：仅在各自训练池内将 4 张图拼为 `1920×1440` 四宫格（SFT 配额 25%，RL 配额 35%），并将约 15% 双目标题转为 VQA、对其余约 40% RL 双目标题注入交换/镜像错误提示，迫使模型核验图像而非照抄坐标。
- **几何一致性多轮 GRPO**：奖励由格式（0.2）、定位（1.0）、答案（1.0）、预测框–答一致性（0.80）及二次观察成本（-0.08）构成；通过 `disable_adapter()` 复用合并后的 SFT 权重作为零额外模型显存的冻结参考策略，并按真实采样 token ID 逐轮回放。

## 四、图表索引

| 图表 | 说明 |
| --- | --- |
| [architecture.pdf](figures/architecture.pdf) | 双路径主动观察路由、512px 裁剪与两阶段训练目标 |
| [benchmarks.pdf](figures/benchmarks.pdf) | 12 项基准准确率热力图与 95% 配对 bootstrap 森林图 |
| [training.pdf](figures/training.pdf) | SFT 损失、GRPO 总奖励、主动放大率与 KL 散度曲线 |
| [diagnostics.pdf](figures/diagnostics.pdf) | 留出集干净视图对称率与 swap / mirror 错提示跟从率 |
| [errors.pdf](figures/errors.pdf) | 全量 10,803 题的格式、定位与答案错误分解 |
| [pareto.pdf](figures/pareto.pdf) | 三档分辨率子集下的准确率–延迟前沿 |

## 五、快速开始

### 离线检查与复现图表（CPU）

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,plots]'
.venv/bin/ruff check .
.venv/bin/ruff format --check src tests scripts
.venv/bin/pytest -q
python scripts/make_figures.py --steps results/steps/*/steps.jsonl \
  --evaluation results/eval_summary.json --pairwise results/pairwise_comparisons.json \
  --latency results/latency.json --out runs/figures
```

### GPU 训练与评测（目标环境：4×L40，Python 3.12）

完整数据准备、环境变量、分片评测与合并命令见 [docs/post-training.md](docs/post-training.md)。核心训练流程如下：

```bash
python -m pip install -e '.[data,train,plots]'
python standalone/fetch.py model images benchmarks
python scripts/prepare_v2_data.py --refcoco-dir "$REFCOCO_DIR" \
  --diagnostic-dir data --external-dir data --out data/v2 \
  --fetch-benchmarks --download-missing --workers 8 \
  --sft-size 4000 --rl-size 3000 --eval-size 1000 --per-image 6 --seed 42

accelerate launch --multi_gpu --num_processes 4 scripts/train_sft.py --config configs/sft_coldstart.toml
accelerate launch --multi_gpu --num_processes 4 scripts/train_sft.py --config configs/ablation_lang_r8.toml
accelerate launch --multi_gpu --num_processes 4 scripts/train_grpo.py --config configs/grpo_single_turn.toml
accelerate launch --multi_gpu --num_processes 4 scripts/train_grpo.py --config configs/grpo_active_zoom.toml
```

## 六、仓库结构

本分支已移除与 V2.2 主线实验无关的旧版阶段文件（`legacy/`）、废弃测试及临时规划文档。早期 V1 完整历史快照保留在 Git 提交 `255472c` 中，如需回溯可执行 `git archive 255472c`。

| 路径 | 作用 |
| --- | --- |
| [src/vlm_grounding/](src/vlm_grounding/) | 核心包：数据构建与去重、几何裁剪、模型封装、主动观察推理、SFT/GRPO 训练、统计评测与绘图 |
| [scripts/](scripts/) | CLI 入口：数据制备、SFT/GRPO 训练、分片评测、结果合并、延迟剖析、图表生成 |
| [configs/](configs/) | 5 份实验配置（`sft_coldstart`、`ablation_lang_r8`、`grpo_single_turn`、`grpo_active_zoom`、`eval_suite`） |
| [data/](data/) | `prepare_v2_data.py` 使用的冻结诊断输入清单（`val.jsonl`、`heldout.jsonl`） |
| [standalone/](standalone/) | 模型权重与公开基准数据下载清单及校验工具 |
| [results/](results/) · [figures/](figures/) | V2.2 全量汇总指标、配对统计、延迟画像、定性案例、训练日志与 6 张矢量 PDF |
| [docs/](docs/) | 中文技术报告、面试问答手册与复现运行手册 |
| [tests/](tests/) | 离线单元测试与回归测试（CI 覆盖 Python 3.11 / 3.12） |

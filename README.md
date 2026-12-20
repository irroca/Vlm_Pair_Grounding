# 视觉语言模型应该何时“再看一眼”？

**基于 Qwen3-VL-4B-Instruct 的尺度感知主动放大与反事实 GRPO（V2.2）**

[技术报告](docs/REPORT.md) · [面试与答辩手册](docs/INTERVIEW_QA.md) · [实验数据](results/)

![双路径主动放大示意图](figures/method_overview.png)

## 简介

本项目解决视觉语言模型在空间定位中的三类典型缺陷：**未微调协议崩溃（74.2% 格式失败）**、**错误坐标提示盲目迎合**、以及**无再观察时的“框对答反”**。

我们以 `Qwen3-VL-4B-Instruct` 为底座，通过 **池内 2×2 高清拼图 + 40% 反事实错提示 + 尺度感知双路径 SFT + 多轮可验证 GRPO**（奖励格式、定位、答案、框答一致与放大成本），让模型自主决定何时裁剪放大并复核自身框坐标。

![核心评测集准确率与配对增益](figures/core_results.png)

## 核心结果一览

以下为聚焦研究问题的核心切片（完整 12 份清单与 7 变体指标见 [`results/eval_summary.json`](results/eval_summary.json) 与 [`results/pairwise_comparisons.json`](results/pairwise_comparisons.json)）：

| 切片 | 题数 | `base` | `grpo_single` | `sft` | **`grpo_active`** | `active − sft` (pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| RefCOCO `val` | 1,000 | 26.3% | 87.2% | 91.7% | **92.6%** | **+0.90** `[+0.39, +1.53]` |
| RefCOCO `testA` | 1,000 | 25.0% | 85.9% | 92.8% | **93.1%** | +0.30 `[-0.21, +0.82]` |
| RefCOCO+ `testA` | 1,000 | 20.7% | 84.2% | **89.9%** | **89.9%** | +0.00 `[-0.79, +0.76]` |
| 留出 干净（`clean`） | 384 | 0.0% | 76.6% | 89.3% | **90.1%** | +0.78 `[-0.52, +2.08]` |
| 留出 交换提示（`swap`） | 384 | 0.5% | 72.4% | 87.8% | **89.8%** | **+2.08** `[+0.52, +3.91]` |
| 留出 镜像提示（`mirror`） | 384 | 0.3% | 69.8% | 68.5% | **75.5%** | **+7.03** `[+3.91, +10.16]` |
| `V*` | 191 | 47.1% | 59.7% | 57.6% | **60.7%** | **+3.14** `[+0.52, +6.28]` |
| **全量汇总（`all`）** | **10,803** | **19.7%** | **74.1%** | **81.4%** | **82.6%** | **+1.14** `[+0.81, +1.47]` |

## 快速复现

### 离线检查与重绘报告图表（CPU）

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev,plots]'
.venv/bin/ruff check . && .venv/bin/pytest -q
.venv/bin/python scripts/make_report_diagrams.py
```

### GPU 数据制备与训练（目标环境：4×L40，Python 3.12）

```bash
python -m pip install -e '.[data,train,plots]'
python standalone/fetch.py model images benchmarks
python scripts/prepare_v2_data.py --refcoco-dir "$REFCOCO_DIR" \
  --diagnostic-dir data --external-dir data --out data/v2 \
  --fetch-benchmarks --download-missing --workers 8 \
  --sft-size 4000 --rl-size 3000 --eval-size 1000 --per-image 6 --seed 42

accelerate launch --multi_gpu --num_processes 4 scripts/train_sft.py --config configs/sft_coldstart.toml
accelerate launch --multi_gpu --num_processes 4 scripts/train_grpo.py --config configs/grpo_active_zoom.toml
python scripts/eval_suite.py --config configs/eval_suite.toml --batch-size 4 --out runs/suite.json
```

> 可选对照配置见 `configs/ablation_lang_r8.toml` 与 `configs/grpo_single_turn.toml`；部署推理时建议对 RL 适配器调用 `merge_and_unload()` 消除未合并 LoRA 的前向开销。

## 精简仓库结构

| 路径 | 说明 |
| --- | --- |
| [src/vlm_grounding/](src/vlm_grounding/) | 核心包：数据与去重、几何裁剪、主动放大推理、SFT/GRPO 训练、统计评测与绘图 |
| [scripts/](scripts/) | 训练、数据制备、分片评测、延迟剖析与 `make_report_diagrams.py` |
| [configs/](configs/) | 实验配置（SFT / GRPO / 评测清单） |
| [data/](data/) · [standalone/](standalone/) | 冻结诊断清单（`val.jsonl`、`heldout.jsonl`）与权重/数据校验下载工具 |
| [results/](results/) · [figures/](figures/) | 实验原始汇总 JSON、500 步日志与 4 张中文 PNG 图表 |
| [docs/](docs/) | 精简中文 [技术报告](docs/REPORT.md) 与 [面试问答手册](docs/INTERVIEW_QA.md) |
| [tests/](tests/) | 离线单元测试与回归测试（CI 覆盖 Python 3.11 / 3.12） |

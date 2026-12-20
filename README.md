# When should a vision-language model look again?

**Qwen3-VL-4B-Instruct · Spatial grounding, active zoom and counterfactual GRPO**

[Technical report](docs/REPORT.md) · [面试与答辩手册 / Interview guide](docs/INTERVIEW_QA.md) · [Architecture PDF](figures/architecture.pdf) · [Runbook](docs/post-training.md) · [Results](results/)

## Executive summary

Give the model a photo, ask whether the fork is to the right of the bowl, and supply plausible but mirrored coordinates. In [held-out example 14](docs/REPORT.md#7-qualitative-case-studies), SFT and active GRPO request **the same crop**. SFT retains the misleading bowl box and answers left. Active GRPO moves the bowl back and answers right. Single-turn GRPO finds both objects and still says left.

Across **10,803 questions**, active GRPO scores **82.6%** against **81.4%** for its supervised starting point. It corrects 214 misses and turns 91 previously correct answers into errors. The clearest improvement over SFT comes on held-out mirror hints, where accuracy rises from **68.5% to 75.5%**. Its answer still matches the wrong hint on **24.5%** of mirror-hint questions, down from **31.2%** for SFT.

The deployment trade-off is substantial. Language-only SFT reaches **82.3%** overall. Active GRPO has a small, uncertain lead over it and takes **5,372 ms** on average per standard profiling request, compared with **2,954 ms** for merged multimodal SFT. The RL adapter was left unmerged. The [compute analysis](docs/REPORT.md#6-compute-latency-token-and-memory-analysis) and [failure cases](docs/REPORT.md#7-qualitative-case-studies) explain what to test before deployment.

## Key innovations

- **Learn when to crop.** Scale-aware demonstrations teach a direct answer or one crop. The second turn sees both views and reports boxes in the original frame. Pair demonstrations give the center calculation on either path. [Open the architecture diagram (PDF)](figures/architecture.pdf) to follow both turns.
- **Test whether coordinates override vision.** Split-local 2×2 scenes shrink targets in context. Swapped and reflected hints challenge the policy to verify the supplied coordinates. The [anti-sycophancy diagnostics](figures/diagnostics.pdf) separate answer symmetry, correctness and hint following.
- **Train against verifiable outcomes.** GRPO rewards format, localization, answers and agreement with predicted box centers, with a cost per crop. Disabling the RL adapter exposes the frozen SFT reference in memory. [Conditional replay](src/vlm_grounding/train/grpo.py) scores the sampled token IDs against the images available at each turn.
- **Measure what changes.** Image-clustered comparisons keep repeated questions and views together. The [error breakdown](figures/errors.pdf) separates schema failures from localization and answer errors. Base fails the strict output contract on 74.2% of rows, so the SFT comparison is especially informative.

## Main benchmark results

Accuracy in percent, higher is better. Bold marks each row maximum. RefCOCO and RefCOCO+ are balanced project subsets with single-object and pair tasks. Singles require IoU ≥ 0.5, pairs require the correct direction after a valid two-box response, and VQA requires the correct option. **Overall** pools all rows, including validation. The held-out row includes clean, swap and mirror probes.

| Split | Rows | base | heuristic | highres | lang_r8 | sft | grpo_single | grpo_active |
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

[Evaluation summary](results/eval_summary.json) · [Split manifest](results/manifest.json) · [Variant settings](configs/eval_suite.toml)

`base` and `highres` use one pass with visual token caps of 384 and 1,024 per image. `heuristic` can recrop a small valid prediction. `lang_r8` adapts language attention only. `sft` also adapts language MLPs, vision blocks and mergers via rank-16 LoRA. Both SFT variants can zoom. The two GRPO runs start from `sft`, with zoom disabled for `grpo_single`.

### Which comparisons hold up?

[Paired differences](results/pairwise_comparisons.json) use unrounded scores and 5,000 stratified source-cluster resamples. Intervals are nominal, in percentage points. Rescued and spoiled are the two discordant McNemar counts, measured in questions.

| Candidate − baseline | Slice | Rows | Δ (pp) | 95% CI (pp) | Rescued / spoiled |
| --- | --- | ---: | ---: | ---: | ---: |
| `grpo_active` − `sft` | `all` | 10,803 | +1.14 | [+0.81, +1.47] | 214 / 91 |
| `grpo_active` − `sft` | `diagnostic-heldout/mirror` | 384 | +7.03 | [+3.91, +10.16] | 32 / 5 |
| `grpo_active` − `sft` | `vstar` | 191 | +3.14 | [+0.52, +6.28] | 7 / 1 |
| `grpo_active` − `grpo_single` | `all` | 10,803 | +8.49 | [+7.60, +9.37] | 1,366 / 449 |
| `sft` − `lang_r8` | `all` | 10,803 | -0.82 | [-1.50, -0.14] | 508 / 597 |
| `grpo_active` − `lang_r8` | `all` | 10,803 | +0.31 | [-0.34, +1.02] | 544 / 510 |

Single-turn RL loses **7.35 pp** relative to SFT. Among pairs, agreement between predicted boxes and answers falls from **92.0% to 79.0%**. The largest depth regression appears on CV-Bench 3D, while single-turn RL has the highest BLINK score. The higher-budget base leads V\*, and `lang_r8` leads both HR splits. The active policy zooms on every pair and skips every single-object question. Within-task difficulty selection remains open.

## Visual gallery

Each link opens a vector PDF. The tables above include the heuristic baseline and diagnostic validation row omitted from the benchmark heatmap.

| Figure | What to inspect |
| --- | --- |
| [Architecture](figures/architecture.pdf) | Direct answer, crop observation and training objectives |
| [Training](figures/training.pdf) | Loss, reward, zoom and KL over the four runs |
| [Benchmarks](figures/benchmarks.pdf) | Accuracy and paired changes against SFT and single-turn GRPO |
| [Diagnostics](figures/diagnostics.pdf) | Clean view pairs and two kinds of misleading hint |
| [Errors](figures/errors.pdf) | Strict format, localization and answer failures |
| [Pareto frontiers](figures/pareto.pdf) | Accuracy versus latency on separate profiling subsets |

## Reproducibility quick start

### Offline CPU checks and figures

From the repository root, use Python ≥ 3.11. After installation, the tests and [figure build](scripts/make_figures.py) work offline without model weights or source photos. Optional dependency tests may skip.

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

### Data and training on the four-L40 target

Use a fresh Python 3.12 GPU environment with the CUDA stack in the [runbook](docs/post-training.md). Set `REFCOCO_DIR` to a cache with `train.json` or `train.parquet` and the `val`, `testA`, `testB`, `plus-testA` and `plus-testB` Parquets. Supply their image bytes via embedded records, files or archives. The [public inventory](standalone/public.jsonl) covers the model, frozen diagnostic images and external 3D benchmarks. The [builder](scripts/prepare_v2_data.py) can fetch V\*, HR-Bench and missing COCO images. The [SFT](scripts/train_sft.py) and [GRPO](scripts/train_grpo.py) commands expect new run directories.

```bash
python -m pip install -e '.[data,train,plots]'
python standalone/fetch.py model images benchmarks
python scripts/prepare_v2_data.py --refcoco-dir "$REFCOCO_DIR" \
  --diagnostic-dir data --external-dir data --out data/v2 \
  --fetch-benchmarks --download-missing --workers 8 \
  --sft-size 4000 --rl-size 3000 --eval-size 1000 --per-image 6 --seed 42

for cfg in sft_coldstart ablation_lang_r8; do
  accelerate launch --multi_gpu --num_processes 4 scripts/train_sft.py \
    --config "configs/$cfg.toml" || exit 1
done
for cfg in grpo_single_turn grpo_active_zoom; do
  accelerate launch --multi_gpu --num_processes 4 scripts/train_grpo.py \
    --config "configs/$cfg.toml" || exit 1
done
```

Compare `data/v2/manifest.json` with the [recorded counts and evaluation digests](results/manifest.json) before interpreting a rerun. Cache contents, source revisions and paths can change a build. The [training logs](results/steps/) record time and allocated memory but omit GPU identity and world size.

### Sharded evaluation and latency

Run in Bash. Each [evaluation worker](scripts/eval_suite.py) processes a disjoint stride of the same manifests for all variants. [Merge](scripts/merge_eval.py) the raw shards against each desired baseline to reproduce the paired comparisons. The compact summaries in `results/` omit the full prediction arrays.

```bash
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python scripts/eval_suite.py --config configs/eval_suite.toml \
    --batch-size 4 --shard "$i/4" --out "runs/suite-$i.json" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || exit 1; done
for b in sft grpo_single lang_r8 highres; do
  python scripts/merge_eval.py runs/suite-{0,1,2,3}.json --baseline "$b" \
    --out "runs/vs-$b.json" || exit 1
done
CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_latency.py --config configs/eval_suite.toml \
  --warmup 3 --limit 40 --manifests data/v2/{diagnostic-val,diagnostic-heldout,val,vstar,hr-4k,hr-8k}.jsonl \
  --out runs/latency.json
```

This [profiling example](scripts/benchmark_latency.py) limits each manifest before grouping by long edge. [Saved timings](results/latency.json) cover `standard` (120), `highres` (80) and `above_4k` (40). The saved file omits the sampled UIDs and launch command. Use full evaluation rows for benchmark claims.

## Repository map

| Location | Contents |
| --- | --- |
| `main` · `feat/vlm-post-training-v2` | V2.2 release and research history, with [configs](configs/), [entry points](scripts/) and the [Python package](src/vlm_grounding/) |
| [Data](src/vlm_grounding/data/) · [geometry](src/vlm_grounding/geometry.py) · [controller](src/vlm_grounding/inference/active_zoom.py) | Split construction, prompts, crop coordinates and batching |
| [Training](src/vlm_grounding/train/) · [evaluation](src/vlm_grounding/eval/) · [plots](src/vlm_grounding/viz/) · [tests](tests/) | Objectives, replay, bootstrap, timing and verification |
| [Results](results/) · [figures](figures/) · [case transcripts](results/case_studies.json) | Saved measurements and selected examples. V2 weights and full per-question runs require separate storage or regeneration. |
| Commit `255472c` · [legacy/](legacy/README.md) | Original V1 snapshot and curated historical archive. V1 used different prompts and scoring. |

For the complete V1 tree, extract `git archive 255472c` into a separate directory and run `python -B standalone/verify.py --files-only` there. The [four-stage retrospective](legacy/stage4/README.md) explains why box quality, answer consistency and extra calls are tracked separately.

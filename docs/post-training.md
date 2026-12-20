# Post-training Qwen3-VL with active zoom

Run commands from the repository root in the server environment. The experiment configs target four L40 GPUs, Python 3.12, Torch 2.8.0+cu128, Transformers 4.57.6, PEFT 0.18.1 and Accelerate 1.12.0. Keep the existing CUDA build. Install the package with `python -m pip install -e . --no-deps` when those packages, PyArrow, Pillow, NumPy and huggingface_hub are present. Plotting needs matplotlib. The optional extras are `data`, `train`, `plots` and `dev`.

## Prepare data

Set `REFCOCO_DIR` to the source cache and keep the frozen diagnostic JSONL and external 3D Parquet files in `data/`, or override their directories.

```bash
python scripts/prepare_v2_data.py --refcoco-dir "$REFCOCO_DIR" \
  --diagnostic-dir data --external-dir data --out data/v2 \
  --fetch-benchmarks --download-missing --workers 8 \
  --sft-size 4000 --rl-size 3000 --eval-size 1000 --seed 42
```

Omit both download flags for offline use. The Hugging Face snapshots go into `data/v2/sources/{vstar,hr}`. COCO inputs may come from embedded images, local image files or JPEG members in the ZIP caches. Pass `--image-zip /path/to/val2017.zip` once per additional archive. An annotations-only ZIP cannot supply image bytes. The frozen diagnostics require the original bytes matching their SHA-256 values. If necessary, restore them with `python standalone/fetch.py images`.

The builder groups flat Parquet references by numeric image ID and reads their boxes as pixel XYXY. Nested annotations use pixel XYWH. A shared test image can supply the pixels for a RefCOCO+ question. Training combines `train.json` and `train.parquet` when available, excluding diagnostic and evaluation IDs.

The builder uses local training images first. New train2014 downloads must decode as JPEG and match the written digest. A sidecar pins subsequent reads. For an independent check on first download, supply `--train-hashes` with a JSON map of numeric ID strings to trusted SHA-256 values. Missing source rows, excluded duplicates, actual source and record counts and task mix are recorded in `manifest.json`. An undersized training pool causes the CLI to exit with an error. Use a fresh output directory when changing the set of input splits.

Each JSONL row identifies the source image and path, original dimensions, file and canonical mirrored RGB hashes, question, task, global XYXY boxes, label, split and question UID. The builder reserves evaluation identities before training and assigns each training image to one pool. Overlapping RefCOCO and RefCOCO+ IDs are assigned to one evaluation split with a seeded draw. These are balanced subsets, so their accuracies refer to the emitted manifests. The sampler alternates singles and pairs when available, cycling directions and same-category strata. Pair labels use box centers with a minimum separation of 20 normalized units along the queried axis.

To refresh training with an existing evaluation suite, run this from the original working directory.

```bash
python scripts/prepare_v2_data.py --refcoco-dir "$REFCOCO_DIR" --out data/v2 \
  --train-only --sft-size 4000 --rl-size 3000 --per-image 6 --seed 42
```

The refresh checks the split inventory, row identities and image file hashes. It reuses the recorded mirror-invariant RGB fingerprints without decoding evaluation images. It writes the two training JSONLs and updates training statistics in `manifest.json`. New full builds retain reservations for source images omitted by evaluation sampling. Older builds cover the emitted rows and gain evaluation JSONL checksums on their first successful refresh. Add `--download-missing` if the local training cache is too small.

Each training source contributes up to six target tasks by default. When a pool has at least four distinct sources, the builder places 25% of SFT tasks and 35% of RL tasks on 1920×1440 grids. Each grid uses four images from that pool. The question names the target quadrant and all boxes use the full canvas. Composite rows record `source_image_ids` in reading order and a zero-based `quadrant` for the target. The total row budgets stay fixed.

For both standard and composite scenes, about 15% of pairs become two-choice direction questions with randomized option order. Only SFT retains internal crop targets for those questions. About 40% of the remaining RL pairs include an unverified hint. Swaps exchange the two roles and mirrors flip horizontal coordinates on x-axis questions. The original boxes and direction remain the targets.

## Protocol

All predictions use original-image coordinates in [0,1000], including after zoom. A single-target completion contains `<boxes>[[x1,y1,x2,y2]]</boxes><answer>found</answer>`. Pair completions contain boxes in A, B order followed by the direction. Multiple choice requires only the answer letter inside the answer tag. An optional `<reason>` span can precede the action.

Demonstrations answer clear targets directly. A crop is demonstrated for a target below 4.5% area or 180 normalized units on either side, a same-category pair, an image with a long edge of at least 1500 pixels, a training counterfactual probe or an explicit coarse box. Synthetic requests expand the target outward to a 25-unit grid. Turn one can request `<zoom bbox="[100,100,200,200]"/>`. The environment expands the window, preserves its aspect ratio at 512 pixels on the long edge, and reports the actual crop extent using `restore_box`. The second request includes the original image as well as the crop. Both roles remain in the global frame even if one is outside the crop. A second zoom or malformed completion is a miss. Heuristic cropping retains a valid first answer if refinement fails.

## Train

Use distinct output directories for smoke runs. These commands assume the model directory in the TOML files already contains the processor and weights.

```bash
accelerate launch --multi_gpu --num_processes 4 scripts/train_sft.py \
  --config configs/sft_coldstart.toml --max-steps 1 --output runs/smoke-sft
accelerate launch --multi_gpu --num_processes 4 scripts/train_sft.py \
  --config configs/sft_coldstart.toml
accelerate launch --multi_gpu --num_processes 4 scripts/train_grpo.py \
  --config configs/grpo_active_zoom.toml --max-steps 1 --output runs/smoke-grpo
accelerate launch --multi_gpu --num_processes 4 scripts/train_grpo.py \
  --config configs/grpo_single_turn.toml
accelerate launch --multi_gpu --num_processes 4 scripts/train_grpo.py \
  --config configs/grpo_active_zoom.toml
accelerate launch --multi_gpu --num_processes 4 scripts/train_sft.py \
  --config configs/ablation_lang_r8.toml
```

Both GRPO configs expect `runs/sft/final`. To test GRPO using just the smoke SFT checkpoint, set the model's `sft` field in a copy of the GRPO config to `runs/smoke-sft/final`. Each run writes its config, step telemetry, periodic adapters and a final adapter. These are adapter checkpoints for inference and subsequent stages. Optimizer and RNG state are not saved.

SFT masks every token outside the assistant body and its terminating token after image expansion. Validation reports the mean example loss on the configured prefix of the validation manifest. The pixel budget applies to each image independently. The multimodal adapter targets language attention and MLPs, visual attention and MLPs, the main merger and the DeepStack mergers. The patch embedding and output head remain frozen.

GRPO first merges SFT into the BF16 base, then attaches fresh LoRA weights. Disabling only that adapter gives the frozen merged SFT reference without allocating another model. Evaluating an RL adapter requires the same base and SFT checkpoint. Replay scores each turn's exact sampled IDs, including EOS, conditional on that turn's prompt and images. Temperature and forbidden vision tokens match sampling. Inner epochs reuse detached old log probabilities and the same reference. The clipped surrogate uses the smaller of the clipped and unclipped objectives. The token KL estimate is `exp(d) - 1 - d` for `d = log p_ref - log p_policy`. Each trajectory averages over its assistant tokens. DDP normalizes by the global active group count. All-flat attempts log `updated=false` and consume a step without advancing the scheduler.

Both GRPO presets weight format by 0.2, mean role localization and answer by 1 each and geometric consistency by 0.80. A second turn costs 0.08. Invalid trajectories receive only the applicable cost. Single-target correctness requires IoU at least 0.5. Pair correctness uses the requested direction, with box quality and consistency reported separately.

## Evaluate and profile

```bash
python scripts/eval_suite.py --config configs/eval_suite.toml --batch-size 4 --out runs/suite.json
python scripts/benchmark_latency.py --config configs/eval_suite.toml \
  --warmup 3 --limit 64 --out runs/latency.json
python scripts/make_figures.py --steps runs/sft/steps.jsonl runs/grpo_active/steps.jsonl \
  --evaluation runs/suite.json --latency runs/latency.json --out runs/figures
```

Select available variants with `--variants base highres heuristic` and subsets with `--manifests data/v2/val.jsonl`. The first selected variant is the paired baseline. Omit `--limit` for full coverage. It truncates each manifest and can leave an incomplete diagnostic pair. Adjust `max_tokens` in each variant to compare budgets such as 768, 1024 or 1280.

To evaluate variants concurrently, give each GPU a separate output and use the same manifests and limits. Merge after both jobs succeed. The merge recomputes paired bootstrap statistics from predictions, using `base` by default. Set `--baseline NAME` to choose another variant. Pass the same `--config` to all three commands if using a custom bootstrap configuration.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_suite.py --variants base highres --out runs/gpu0.json &
first=$!
CUDA_VISIBLE_DEVICES=1 python scripts/eval_suite.py --variants sft grpo_active --out runs/gpu1.json &
second=$!
wait "$first" && wait "$second" && \
  python scripts/merge_eval.py runs/gpu0.json runs/gpu1.json --out runs/eval.json
```

To distribute a heavy variant, use zero-based `--shard IDX/N`. Each worker takes every Nth row after the per-manifest limit. For example, run this Bash block with an existing `runs/base.json` covering the same questions.

```bash
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python scripts/eval_suite.py --variants highres \
    --shard "$i/4" --out "runs/highres-$i.json" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || exit 1; done
python scripts/merge_eval.py runs/base.json runs/highres-{0,1,2,3}.json --out runs/eval.json
```

Merge all shards of each variant together. The merger checks options and UID uniqueness, restores input order and recomputes paired statistics across the complete predictions.

Reports include per-split and task slices, same-category pairs, CV-Bench shortcut conflicts, direction changes under reflection, both-view accuracy and the fraction of counterfactual answers matching the supplied hint. The latter can include incidental mistakes. Every UID counts, including malformed responses. Bootstrap draws resample whole sources within split and source stratum. Rescued and spoiled counts compare aligned questions.

The profiler synchronizes CUDA around each request, starting with a decoded RGB image. Timing includes preprocessing, generation, cropping and parsing. Visual token counts include the repeated original image on turn two. Peak memory is allocated GPU memory including the model. Frontiers compare accuracy and mean latency separately for original long sides below 1500 pixels, 1500–4096 pixels and above 4096 pixels.

The [V2.2 technical report](REPORT.md) covers the [benchmark scores](../results/eval_summary.json), [paired comparisons](../results/pairwise_comparisons.json), [training logs](../results/steps/) and [latency profiles](../results/latency.json). The [six figures](../figures/) include the [accuracy–latency frontiers](../figures/pareto.pdf). The saved profiles contain 120 standard, 80 high-resolution and 40 above-4K requests per variant. The example above selects a new sample. Its per-manifest limit does not specify the number of requests in each size group.

To rebuild all six figures offline from the saved measurements, use the [CPU quick start](../README.md#offline-cpu-checks-and-figures). It passes all four step logs and the paired comparison file to the plotting script.

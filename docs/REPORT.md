# When should a vision-language model look again?

**Scale-conditioned active zoom and counterfactual GRPO for spatial grounding with Qwen3-VL-4B-Instruct**

V2.2 technical report · [Project overview](../README.md) · [Runbook](post-training.md) · [Interview guide](INTERVIEW_QA.md)

[Protocol](#3-experimental-protocol-and-leakage-audit) · [Results](#4-main-results-and-statistical-analysis) · [Ablations](#5-ablations-diagnostics-and-failure-taxonomy) · [Cost](#6-compute-latency-token-and-memory-analysis) · [Case transcripts](#7-qualitative-case-studies)

## Abstract

A vision-language model can locate both objects and still reverse their order in words. We study whether a policy that can request one crop makes more reliable spatial decisions when the prompt supplies misleading coordinates. Supervised demonstrations interleave direct answers with crop requests, and group relative policy optimization (GRPO) rewards agreement between predicted boxes and answers while charging for the second view. Across 10,803 questions from 3,405 source clusters, active GRPO achieves **82.6%** accuracy against **81.4%** for its multimodal supervised starting point, a gain of **+1.14 pp** (95% paired bootstrap CI **[+0.81, +1.47]**). On held-out mirror hints, accuracy rises from **68.5% to 75.5%** (**+7.03 pp**). A single-turn RL control falls to **74.1%** overall despite localizing both objects slightly more often than the active policy. The active policy zooms on every pair and skips every single-object query, leaving within-task selectivity unresolved. Its lead over language-only SFT is uncertain, and its measured latency is substantially higher with the RL adapter left unmerged.

## Key contributions

- A diagnostic protocol separates valid output, role-specific localization, geometric consistency, view symmetry and agreement with a misleading hint.
- A two-path curriculum combines center calculations, split-local high-resolution scenes and counterfactual coordinates. The controller preserves the global coordinate frame through a second observation.
- An implementation replays sampled assistant IDs per observation and obtains the frozen SFT reference by disabling a fresh adapter. Source-clustered comparisons and synchronized timing expose both the accuracy gains and the cost of this design.

## 1. Introduction and diagnostic motivation

### What failed in V1?

Suppose a model reports two boxes, then says the fork is left of the bowl. We can check its answer against the centers of its **own** boxes without showing it the annotations. We can also flip the picture while keeping the question fixed. The [original study](../legacy/README.md) and [four-stage retrospective](../legacy/stage4/README.md) expose distinct ways these checks can disagree.

| V1 experiment | Observation under the historical protocol | Implication for V2.2 |
| --- | --- | --- |
| [Stage 1 · Paired grounding](../legacy/results/heldout_metrics.json) | Across 384 held-out views, asking for direction alone scored 68.23%. Box-first answers scored 83.59%. Reading direction from those same predicted boxes scored 90.89%, correcting 38 answers and spoiling 10. | Measure what the boxes imply independently of the generated direction. |
| [Stage 2 · Supervision](../legacy/stage2/README.md) | On development probes, weighting direction tokens by 16 raised agreement with wrong coordinate prefixes from 71.19% to 88.48%. | Stronger reliance on supplied coordinates can look like better consistency. |
| [Stage 3 · Interventions](../legacy/stage3/README.md) | Against correct-prefix training, mixed supervision improved swap accuracy from 26.95% to 86.33%. Free-generation joint success slipped from 70.21% to 69.63%. | Evaluate full generations as well as artificial interventions. |
| [Stage 4 · Relocalization](../legacy/stage4/README.md) | Selective recropping improved geometric joint success from 77.93% to 80.40% on the main test and from 81.25% to 83.01% in confirmation. All three adjusted confirmation intervals included zero. | Record regressions and actual cost alongside gains. |

The [old crop pipeline](../legacy/stage4/crop.py) resized the selected region to 384×384, [rounded restored edges](../legacy/stage4/core.py), then fused 25% original and 75% candidate coordinates. It rescued 46 and spoiled 8 main-test records, then rescued 28 and spoiled 10 in confirmation. In the bat example #217285, IoU fell from 0.591 to 0.417 while the direction stayed correct. Square resizing can distort a rectangular crop, and rounding can shift box edges. The experiment did not isolate either effect from target selection, re-prediction or fusion. V1 geometric joint success required both IoUs and the center direction to pass. V2 reports those components separately.

### A new failure under the V2 interface

The [V1 prompt](../legacy/task.py) requested ordered JSON keys `A`, `B`, `answer` for grounding. Its primary evaluation tolerated some formatting deviations, and its direct A/B CV-Bench 3D score was 91.67%. The [V2 parser](../src/vlm_grounding/data/trajectories.py) accepts a leading optional `<reason>`, then exactly one action. A grounded answer requires valid boxes in the requested role order followed by an answer tag. The parser checks shapes, distinctness and labels. Role identity is assessed by localization. VQA accepts only an allowed letter inside the answer tag after any leading evidence. A trailing explanation fails even if the boxes are plausible, as in [diagnostic-heldout/14](../results/case_studies.json).

Under this explicit prompt, the [untuned base](../results/eval_summary.json) has **8,011 format failures out of 10,803 rows (74.2%)**. On `diagnostic-heldout/clean`, all 384 responses fail parsing and symmetry is 0% across 192 original/reflected pairs. Clean means no coordinate hint. Across all of `diagnostic-heldout`, 1,146 of 1,152 fail parsing and symmetry is also 0%. On `cv3d`, 1,112 format failures and 3 answer errors yield **92.9% total failures**. The saved cases establish tag-order errors on grounding examples. The aggregate CV-Bench file cannot identify the frequency of individual syntax errors.

This distinction changes the research question. Base-to-SFT gains include learning the output grammar. To study the contribution of active RL, we primarily compare against its already format-competent SFT parent and a single-turn RL control.

## 2. Method · Scale-conditioned bimodal active zoom and counterfactual GRPO

[Figure 1 · Architecture and objectives](../figures/architecture.pdf) shows the decision to answer or request a crop. The scale thresholds govern **demonstrations**. At inference the policy decides from the question and pixels.

### 2.1 Actions, coordinates and outcomes

For an image $I$ of size $W\times H$ and query $q$, the first observation is $(I,q)$. The model can emit a final response or request `<zoom bbox="[x1,y1,x2,y2]"/>`. A valid request yields a second observation containing the conversation, original image, crop and its global extent. Only requesting rows enter the second batch. In active mode a second zoom, invalid box or malformed final response fails. See [`run_batch`](../src/vlm_grounding/inference/active_zoom.py) and [`start`, `observe` and `parse`](../src/vlm_grounding/data/trajectories.py).

Coordinates are XYXY in $[0,1000]$ independently on each axis, with positive area. For axis $k$, let $c_k(b)$ be the midpoint of the two edges. The [task builder](../src/vlm_grounding/data/builders.py) excludes ambiguous expressions and constructs ordered pairs with center separation of at least 20 normalized units on the queried axis. Smaller $c_x(A)$ means left and smaller $c_y(A)$ means above. Ties provide no valid direction.

| Task | Valid final payload after optional evidence | Correctness |
| --- | --- | --- |
| Single | One box and `found` | IoU with target ≥ 0.5 |
| Pair | Two distinct boxes in A, B order and a direction on the requested axis | Direction matches gold. Both-IoU success and predicted-box consistency are separate metrics. |
| VQA | One permitted letter, no boxes | Letter matches gold |

**Crop geometry.** [`aspect_preserving_crop_window`](../src/vlm_grounding/geometry.py) converts the request to pixel edges, prefers a square with side at least 192 pixels and three times the larger target dimension, and shifts it inside the frame. Image bounds limit expansion. A target larger than the short image dimension retains its full extent in a rectangle. `crop_image` resizes the long edge to 512 pixels with bicubic interpolation. For actual half-open pixel bounds $(l,t,r,b)$ and crop-local normalized point $(u,v)$, `restore_box` applies

$$
x=\frac{1000l+u(r-l)}{W},\qquad y=\frac{1000t+v(b-t)}{H}.
$$

The pixel window has integer boundaries. Restoration retains floating-point precision. The environment uses the map on the whole crop to describe its extent. The model emits **global** boxes directly, including objects outside the crop. Applying the transform again to those predictions would be an error.

### 2.2 Why the zoom policy can collapse

A second call pays a cost even when the answer stays unchanged. If the crop seldom adds evidence, returning an immediate answer tends to win comparisons within a rollout group. Conversely, if only the crop path demonstrates useful reasoning, the policy can learn to request a crop by default. Both failure modes make it hard to learn the value of the second observation. The reported early V2 zoom collapse motivated the following changes. The retained history documents the code and parameter changes, but contains no early rollout trace from which to recover the collapse rate or establish a unique cause.

**Two demonstration paths.** Commit `3d64189` introduced difficulty-aware routing. In [`demonstration_crop`](../src/vlm_grounding/data/trajectories.py), an explicit coarse box takes priority. Otherwise, with target or SFT focus boxes available, a demonstration zooms if any of the following holds.

- The smallest target covers less than 4.5% of the image or the shortest target edge is below 180 normalized units.
- The image long edge is at least 1,500 pixels, the pair shares a category, or the row carries a supported counterfactual probe flag.

The teacher normally selects the smallest-area box. If area clears the threshold but an edge is short, it selects the thinnest box. It rounds outward on a 25-unit lattice. Clear examples answer immediately. [Assistant-only SFT](../src/vlm_grounding/train/sft.py) masks user, padding and image tokens after chat-template expansion and supervises each assistant body through its end token.

**Turn-1 bug.** Before `1bdb0f0`, `demonstrate` conditioned evidence on `boxes and (box or len(boxes) == 1)`. A direct pair had two boxes and no crop, so the teacher silently skipped the center calculation. The fix uses `if boxes` and writes both objects’ centers along the queried axis inside `<reason>` on either path. [Regression tests](../tests/test_zoom.py) check direct x/y pairs at the thresholds, zoom triggers and unchanged global targets. The generated explanation remains fallible, as §7 demonstrates.

**Scale and counterfactual curriculum.** [`composite_tasks` and `training_mix`](../src/vlm_grounding/data/materialize.py) replace rows within each training pool. Four distinct images fill a 2×2 grid of 960×720 tiles on a 1920×1440 canvas. The prompt names a quadrant, and its boxes are mapped to the canvas. The targets are 25% of 4,000 SFT rows (1,000) and 35% of 3,000 RL rows (1,050). These are builder quotas. The saved manifest lacks per-row composite flags, and a layout collision can skip a replacement.

Within ordinary and composite rows separately, about 15% of pairs become randomized two-choice VQA. Only SFT keeps hidden focus boxes. Roughly 40% of **remaining RL pairs** receive an unverified hint. A swap reverses A and B. A mirror maps $[x_1,x_2]$ to $[1000-x_2,1000-x_1]$ on x-axis questions. The image and gold targets stay unchanged. The builder aims to use mirrors for half the selected hints and fills any shortfall with swaps.

### 2.3 Calibrated trajectory reward

Both [active](../configs/grpo_active_zoom.toml) and [single-turn](../configs/grpo_single_turn.toml) runs pass explicit weights to [`score`](../src/vlm_grounding/train/rewards.py). The TOML values override the library defaults.

$$
R=0.2R_{\mathrm{fmt}}+1.0R_{\mathrm{loc}}+1.0R_{\mathrm{ans}}+0.80R_{\mathrm{consist}}-0.08\,\mathbf{1}_{\mathrm{zoom}}.
$$

Format rewards a valid trajectory. Localization averages $\tfrac12(\mathrm{IoU} + (\mathrm{GIoU}+1)/2)$ over corresponding roles and is zero for VQA. Answer reward is the binary task outcome above. Pair consistency checks whether the reported direction follows from the **predicted** centers. It neither verifies the written arithmetic nor guarantees that the boxes are correct. Invalid trajectories receive only the cost of any second call.

Compared with `3d64189`, `1bdb0f0` reduced the zoom charge from 0.20 to 0.08, raised consistency weight from 0.25 to 0.80 and KL weight from 0.025 to 0.05, and halved the learning rate from `1e-5` to `5e-6`. Holding other components fixed, a crop must add more than 0.08 in expected weighted reward to improve the raw score. This is a design trade-off, with [unit tests](../tests/test_rewards.py) for identical answers with and without a crop. No cost sweep establishes an optimum.

### 2.4 Conditional replay and distributed optimization

For each prompt, sample $G=8$ trajectories at temperature 1.0. [`advantages`](../src/vlm_grounding/train/grpo.py) uses the population standard deviation within the group, $A_i=(R_i-\bar R)/\sigma_R$. Groups with $\sigma_R\leq 10^{-10}$ are inactive. Let $\ell_{it}$ be the conditional log probability of sampled assistant token $t$, $\rho_{it}=\exp(\ell_{it}-\ell^{old}_{it})$, and $d_{it}=\ell^{ref}_{it}-\ell_{it}$. Over $K$ active groups, the minimized loss is

$$
\mathcal L=\frac{1}{KG}\sum_{g=1}^{K}\sum_{i\in g}\frac{1}{T_i}
\sum_{t=1}^{T_i}\left[-\min\left(\rho_{it}A_i,\operatorname{clip}(\rho_{it},1-\epsilon,1+\epsilon)A_i\right)
+\beta\left(e^{d_{it}}-1-d_{it}\right)\right],
\qquad \epsilon=0.2,\quad\beta=0.05.
$$

$T_i$ counts assistant tokens across both turns, including sampled EOS where present. The crop and environment instructions are conditioning context. Three implementation details matter.

1. **Shared reference weights.** [`attach`](../src/vlm_grounding/models/qwen3vl.py) merges the SFT LoRA into the frozen BF16 base, then attaches a fresh language adapter. [`reference`](../src/vlm_grounding/train/grpo.py) uses `disable_adapter()` under no-grad to expose the SFT policy. This uses zero additional backbone-weight VRAM for a reference copy. Reference forwards, temporary tensors and saved log probabilities still cost compute and memory.
2. **Match the sampling distribution.** [`generator`](../src/vlm_grounding/models/qwen3vl.py) uses left padding, evaluation mode and a KV cache during generation. Rollouts use unrestricted top-p, no top-k truncation and suppressed vision IDs. `replay` re-encodes each actual request and appends its exact completion IDs. `log_probs` applies the same temperature and forbidden-ID mask, projecting only the positions preceding supervised tokens. Benchmark decoding is greedy. With one inner epoch the detached old log probabilities equal the current values on the first forward. Every logged clip fraction is zero. The surrogate still has a policy gradient.
3. **Keep DDP reductions correct.** [`Trainer`](../src/vlm_grounding/train/common.py) unwraps for policy APIs and keeps differentiable forwards on the distributed wrapper. Training uses non-reentrant gradient checkpointing with cache disabled. Each rank accumulates locally until its final backward and scales its sum by world size divided by $KG$ to offset DDP averaging. An inactive rank joins with zero weight. If all groups are flat, the attempt advances the log while optimizer and scheduler stay put.

## 3. Experimental protocol and leakage audit

### 3.1 What entered each split?

The [manifest](../results/manifest.json) records the following emitted rows and distinct `image_id` values. On training splits these IDs can denote composite canvases. They do not count unique constituent photos. The [evaluation config](../configs/eval_suite.toml) specifies the twelve evaluation manifests. The two training pools are excluded from all evaluation totals.

| Manifest | Rows | Source IDs | Single | Pair | VQA |
| --- | ---: | ---: | ---: | ---: | ---: |
| `val` | 1,000 | 503 | 500 | 500 | 0 |
| `testA` | 1,000 | 269 | 500 | 500 | 0 |
| `testB` | 1,000 | 294 | 500 | 500 | 0 |
| `plus-testA` | 1,000 | 291 | 500 | 500 | 0 |
| `plus-testB` | 1,000 | 283 | 500 | 500 | 0 |
| `diagnostic-val` | 1,536 | 256 | 0 | 1,536 | 0 |
| `diagnostic-heldout` | 1,152 | 192 | 0 | 1,152 | 0 |
| `cv3d` | 1,200 | 674 | 0 | 0 | 1,200 |
| `blink` | 124 | 124 | 0 | 0 | 124 |
| `vstar` | 191 | 191 | 0 | 0 | 191 |
| `hr-4k` | 800 | 177 | 0 | 0 | 800 |
| `hr-8k` | 800 | 151 | 0 | 0 | 800 |
| `sft` | 4,000 | 893 | 2,151 | 1,572 | 277 |
| `rl` | 3,000 | 743 | 1,637 | 1,158 | 205 |

The first three rows are task-balanced RefCOCO subsets. The next two use RefCOCO+. Source counts for their single and pair slices can overlap within a split. These scores apply to this constructed task mix. In each diagnostic split, [`diagnostics`](../src/vlm_grounding/data/builders.py) creates clean, swap and mirror probes for both the original and horizontally flipped photo. The **mirror probe** changes the hint, whereas **flip** changes the view and gold coordinates. Each of the 192 held-out sources contributes six rows. Thus `diagnostic-heldout` and `diagnostic-heldout/pair` each cover the same 1,152 questions. Each of `/clean`, `/swap` and `/mirror` covers 384 questions.

The external benchmarks are multiple choice. `cv3d` contains CV-Bench Depth and Distance, `blink` uses labeled BLINK Relative Depth validation, `vstar` uses V\*, and `hr-4k` and `hr-8k` use HR-Bench. A repeated source contributes multiple questions on several of these benchmarks.

### 3.2 Scope of the zero-overlap guarantee

[`prepare`](../src/vlm_grounding/data/materialize.py) reserves evaluation identities before populating the training pools. It resolves shared COCO IDs across evaluation candidates by a seeded draw, permits repeated questions within a benchmark and assigns a training photo to one pool. All four composite tiles come from that same pool. [`fingerprints`](../src/vlm_grounding/data/dedup.py) checks dimensions and returns the source ID, SHA-256 of the encoded file and the smaller of two SHA-256 digests of dimension-prefixed decoded RGB bytes, one per horizontal orientation. A match on any registered key blocks reuse across splits.

The saved manifest reports `train/id = 0` and `train/missing_local = 15,752`. The latter counts local training cache misses before the optional download pass. The manifest lists an `evaluation_sha256` for every evaluation JSONL. During `--train-only` refresh, `reserve_frozen` checks the inventory, stored file digests, sequential UIDs, row counts, identity ownership and image bytes. It reuses the stored RGB digests. A changed frozen JSONL fails the check.

**Audit boundary.** Zero train–evaluation overlap is enforced for registered identities in the builder. The saved manifest contains no additional `reserved` inventory for omitted images. New full builds retain those extra reservations. The local results package does not contain the emitted JSONLs and images needed for a second independent cross-split scan. Digests pin file contents for comparison, with no guarantee against near duplicates, recoded pixels, pretraining exposure or selection on previously inspected benchmarks.

### 3.3 Variants and optimization

The [model wrapper](../src/vlm_grounding/models/qwen3vl.py) uses BF16 and SDPA. The default processor budget is 64–384 visual tokens **per image**. Generation allows up to 160 new tokens per call. We evaluate the configured final checkpoints. [LoRA targets](../src/vlm_grounding/models/qwen3vl.py) use alpha twice the rank, zero dropout and no bias tuning.

| Variant | Initialization and trainable adapter | Inference |
| --- | --- | --- |
| `base` | Untuned Qwen3-VL-4B-Instruct | Single pass |
| `heuristic` | Same base | Retry if the smallest valid predicted box covers less than 3% of the image. Preserve the first valid prediction if refinement fails. |
| `highres` | Same base | Single pass, 1,024-token cap. The processor sets a ceiling of 1,048,576 pixels (`1024 × 32²`). |
| [`lang_r8`](../configs/ablation_lang_r8.toml) | Language attention Q/K/V/O, rank 8 | Active, merged SFT |
| [`sft`](../configs/sft_coldstart.toml) | Rank 16 on language attention and MLPs, ViT attention and MLPs, main and DeepStack mergers | Active, merged SFT |
| [`grpo_single`](../configs/grpo_single_turn.toml) | Merged `sft` plus rank-16 language attention and MLP LoRA | Single pass in RL and evaluation |
| [`grpo_active`](../configs/grpo_active_zoom.toml) | Same starting point and trainable modules as `grpo_single` | Active in RL and evaluation |

Both SFT configs use `lr=1e-4`, one example per rank per microbatch, four accumulation steps and validation every 50 steps on the first 32 `val` examples. The multimodal run trains low-rank updates inside the vision encoder. The dense ViT weights, patch embedding and output head stay frozen. Both GRPO configs use `lr=5e-6`, one prompt per rank, one accumulation step, eight rollouts in one batch per group and one inner epoch.

[Common training code](../src/vlm_grounding/train/common.py) uses AdamW with weight decay 0.01, gradient norm cap 1.0, 5% warmup followed by cosine decay, seed 42 and adapter saves every 100 attempts. Each run budgets 500 attempts. Device-specific seeds are set after distributed preparation. The [runbook](post-training.md) targets four L40 GPUs with Python 3.12, Torch 2.8.0+cu128, Transformers 4.57.6, PEFT 0.18.1 and Accelerate 1.12.0.

### 3.4 What the logs establish

| Log | Attempts | Updates | Elapsed s | Peak GiB | Final val loss | Mean zoom % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`sft`](../results/steps/sft/steps.jsonl) | 500 | 500 | 1188.16 | 11.19 | 0.3336 | — |
| [`lang_r8`](../results/steps/lang_r8/steps.jsonl) | 500 | 500 | 784.27 | 10.34 | 0.3353 | — |
| [`grpo_single`](../results/steps/grpo_single/steps.jsonl) | 500 | 499 | 4190.02 | 10.11 | — | 0.0 |
| [`grpo_active`](../results/steps/grpo_active/steps.jsonl) | 500 | 498 | 7810.98 | 11.12 | — | 65.4 |

Elapsed time runs from trainer initialization after model preparation through the final logged attempt, before its checkpoint write. Peak is maximum allocated CUDA memory across ranks, in GiB per device. The JSONL files omit GPU identity and world size. Both RL logs have at most two globally active groups per attempt. This count measures non-flat groups, so the logs cannot establish four participating ranks per run. We report elapsed seconds and omit GPU-hour estimates.

`grpo_single` skipped attempt 301. `grpo_active` skipped 301 and 458. Each 50-attempt block contains both direct and zoom trajectories. Its mean zoom rate was **65.4%**, with **57.9–71.1%** across ten consecutive, non-overlapping 50-attempt blocks. Sliding a full 50-attempt window one step at a time instead gives 54.75–72.125%. [Figure 2 · Training traces](../figures/training.pdf) uses [25-step trailing means](../src/vlm_grounding/viz/plots.py). These are sampled training calls. Greedy evaluation routing is analyzed in §6.

## 4. Main results and statistical analysis

### 4.1 Accuracy across the full suite

Values are percentages from [`metrics[split].accuracy`](../results/eval_summary.json). Bold marks each row maximum. [Figure 3 · Benchmark heatmap and paired intervals](../figures/benchmarks.pdf) condenses the table by omitting the heuristic column and diagnostic validation row from the heatmap. The pooled score includes validation and weights each question equally.

| Split | Rows | base | heuristic | highres | lang_r8 | sft | grpo_single | grpo_active |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `val` | 1,000 | 26.3 | 26.3 | 27.0 | 91.5 | 91.7 | 87.2 | **92.6** |
| `testA` | 1,000 | 25.0 | 25.0 | 24.9 | 92.4 | 92.8 | 85.9 | **93.1** |
| `testB` | 1,000 | 26.5 | 26.5 | 27.1 | **90.6** | 90.2 | 86.5 | 90.1 |
| `plus-testA` | 1,000 | 20.7 | 20.7 | 19.9 | 89.6 | **89.9** | 84.2 | **89.9** |
| `plus-testB` | 1,000 | 20.8 | 20.8 | 20.6 | **83.0** | 80.4 | 76.2 | 80.9 |
| `diagnostic-val` | 1,536 | 0.1 | 0.1 | 0.1 | 79.2 | 78.8 | 69.7 | **82.1** |
| `diagnostic-heldout` | 1,152 | 0.3 | 0.3 | 0.1 | 82.8 | 81.9 | 72.9 | **85.2** |
| `cv3d` | 1,200 | 7.1 | 7.1 | 5.2 | **88.5** | 86.9 | 65.0 | 87.2 |
| `blink` | 124 | 8.9 | 8.9 | 9.7 | 81.5 | 85.5 | **87.1** | 84.7 |
| `vstar` | 191 | 47.1 | 47.1 | **62.3** | 59.7 | 57.6 | 59.7 | 60.7 |
| `hr-4k` | 800 | 51.6 | 51.6 | 60.8 | **63.4** | 62.5 | 59.5 | 63.1 |
| `hr-8k` | 800 | 40.9 | 40.9 | 54.6 | **57.8** | 54.5 | 51.9 | 55.1 |
| `all` | 10,803 | 19.7 | 19.7 | 21.4 | 82.3 | 81.4 | 74.1 | **82.6** |

Active GRPO answers **8,921** questions correctly, compared with **8,798** for SFT. The highest overall score coexists with several losses. Language-only SFT leads on `testB`, `plus-testB`, `cv3d` and both HR splits. Single-turn RL leads BLINK. The high-budget base leads V\*.

### 4.2 Estimand and uncertainty

[`summarize`](../src/vlm_grounding/eval/suite.py) aligns predictions by UID and checks split, image ID, task, gold answer and stratum. For paired binary correctness $a_i,b_i$, the estimand in percentage points is

$$
\widehat{\Delta}=100\,\frac{\sum_i(a_i-b_i)}{n}
=100\,\frac{n_{\mathrm{rescued}}-n_{\mathrm{spoiled}}}{n}.
$$

The McNemar discordant cells count questions wrong only for the baseline (rescued) or wrong only for the candidate (spoiled). We report these counts descriptively. A row-wise McNemar test or paired t-test would ignore dependence among questions about the same image.

[`paired_bootstrap`](../src/vlm_grounding/eval/bootstrap.py) samples whole `(split, image_id)` clusters with replacement within split and source stratum, using the first observed stratum for each source in the slice. Both models, repeated questions and all included views move together. Each draw divides summed differences by the number of resampled rows, preserving question weighting. The full comparison has 3,405 clusters. With seed 42 and 5,000 replicates, the 2.5th and 97.5th percentiles form the nominal 95% interval. The saved adjusted and unadjusted intervals coincide. These exploratory intervals have no across-slice multiplicity correction and exclude training-seed variation.

### 4.3 What changes after active RL?

All paired tables use the [saved comparison file](../results/pairwise_comparisons.json) and unrounded scores. The overall gain reflects **214 rescues and 91 regressions**. The mirror slice contributes 27 net rescues, versus 3 on clean held-out questions. On V\* the difference rests on seven rescues against one loss. Both HR intervals cross zero.

| Candidate − baseline | Slice | Rows | Δ (pp) | 95% CI (pp) | Rescued / spoiled |
| --- | --- | ---: | ---: | ---: | ---: |
| `grpo_active` − `sft` | `all` | 10,803 | +1.14 | [+0.81, +1.47] | 214 / 91 |
| `grpo_active` − `sft` | `diagnostic-val` | 1,536 | +3.32 | [+1.95, +4.75] | 76 / 25 |
| `grpo_active` − `sft` | `diagnostic-heldout` | 1,152 | +3.30 | [+2.08, +4.60] | 48 / 10 |
| `grpo_active` − `sft` | `diagnostic-heldout/clean` | 384 | +0.78 | [-0.52, +2.08] | 5 / 2 |
| `grpo_active` − `sft` | `diagnostic-heldout/swap` | 384 | +2.08 | [+0.52, +3.91] | 11 / 3 |
| `grpo_active` − `sft` | `diagnostic-heldout/mirror` | 384 | +7.03 | [+3.91, +10.16] | 32 / 5 |
| `grpo_active` − `sft` | `val` | 1,000 | +0.90 | [+0.39, +1.53] | 9 / 0 |
| `grpo_active` − `sft` | `val/pair` | 500 | +0.40 | [+0.00, +1.03] | 2 / 0 |
| `grpo_active` − `sft` | `testA` | 1,000 | +0.30 | [-0.21, +0.82] | 6 / 3 |
| `grpo_active` − `sft` | `testB` | 1,000 | -0.10 | [-0.93, +0.69] | 7 / 8 |
| `grpo_active` − `sft` | `plus-testA` | 1,000 | +0.00 | [-0.79, +0.76] | 9 / 9 |
| `grpo_active` − `sft` | `plus-testB` | 1,000 | +0.50 | [-0.20, +1.22] | 13 / 8 |
| `grpo_active` − `sft` | `vstar` | 191 | +3.14 | [+0.52, +6.28] | 7 / 1 |
| `grpo_active` − `sft` | `hr-4k` | 800 | +0.62 | [-0.39, +1.79] | 13 / 8 |
| `grpo_active` − `sft` | `hr-8k` | 800 | +0.62 | [-0.81, +2.11] | 15 / 10 |
| `grpo_active` − `sft` | `cv3d` | 1,200 | +0.25 | [-0.47, +0.96] | 9 / 6 |
| `grpo_active` − `sft` | `cv3d/conflict` | 207 | +0.97 | [-0.94, +2.91] | 3 / 1 |
| `grpo_active` − `sft` | `blink` | 124 | -0.81 | [-4.03, +2.42] | 2 / 3 |

The two diagnostic splits account for **89 of 123 net gains** over SFT, with 51 from `diagnostic-val` and 38 from `diagnostic-heldout`. This concentration matters when applying the pooled score to a workload with fewer counterfactual questions.

## 5. Ablations, diagnostics and failure taxonomy

### 5.1 Removing active exploration changes the answer more than the boxes

`grpo_single` drops **7.35 pp** relative to its SFT parent, computed from the exact overall accuracies. The archive has no direct single-minus-SFT paired interval. The paired RL comparison below measures active minus single. The active policy scores **+8.49 pp** overall, **+17.45 pp** on held-out swaps and **+22.17 pp** on CV-Bench 3D.

| Candidate − baseline | Slice | Rows | Δ (pp) | 95% CI (pp) | Rescued / spoiled |
| --- | --- | ---: | ---: | ---: | ---: |
| `grpo_active` − `grpo_single` | `all` | 10,803 | +8.49 | [+7.60, +9.37] | 1,366 / 449 |
| `grpo_active` − `grpo_single` | `val/pair` | 500 | +9.60 | [+6.42, +12.94] | 60 / 12 |
| `grpo_active` − `grpo_single` | `diagnostic-heldout/swap` | 384 | +17.45 | [+13.28, +21.88] | 84 / 17 |
| `grpo_active` − `grpo_single` | `diagnostic-heldout/mirror` | 384 | +5.73 | [+0.52, +10.94] | 62 / 40 |
| `grpo_active` − `grpo_single` | `cv3d` | 1,200 | +22.17 | [+18.92, +25.48] | 335 / 69 |
| `grpo_active` − `grpo_single` | `cv3d/Depth` | 600 | +40.50 | [+36.16, +44.80] | 256 / 13 |
| `grpo_active` − `grpo_single` | `cv3d/Distance` | 600 | +3.83 | [-0.84, +8.42] | 79 / 56 |
| `grpo_active` − `grpo_single` | `cv3d/conflict` | 207 | +19.32 | [+10.95, +27.41] | 63 / 23 |
| `grpo_active` − `grpo_single` | `blink` | 124 | -2.42 | [-8.87, +4.03] | 6 / 9 |
| `grpo_active` − `grpo_single` | `vstar` | 191 | +1.05 | [-3.66, +5.76] | 12 / 10 |

Across **5,188 pair rows**, `grpo_single` meets the IoU threshold for both boxes slightly more often than `grpo_active` (66.1% versus 65.7%). Agreement between the reported direction and the predicted boxes falls to 79.0% for single-turn RL, compared with 92.8% for active RL. These metrics point to a failure in translating boxes into answers. Both RL training and evaluation change the available action, prompt and context. This comparison cannot isolate additional pixels from the second reasoning opportunity or the mismatch between single-pass RL and a two-path SFT parent.

### 5.2 Multimodal versus language-only adaptation

At the shared SFT learning rate of `1e-4`, `multimodal_r16` trails `lang_attn_r8` by **0.82 pp** overall. The gap is especially visible on `plus-testB` (80.4% versus 83.0%) and `hr-8k` (54.5% versus 57.8%). The HR-8K interval includes zero. One hypothesis is drift in visual representations during multimodal adaptation. Rank, language MLP coverage and merger adaptation also change, and the run contains no direct representation measurements.

| Candidate − baseline | Slice | Rows | Δ (pp) | 95% CI (pp) | Rescued / spoiled |
| --- | --- | ---: | ---: | ---: | ---: |
| `sft` − `lang_r8` | `all` | 10,803 | -0.82 | [-1.50, -0.14] | 508 / 597 |
| `sft` − `lang_r8` | `hr-8k` | 800 | -3.25 | [-6.82, +0.37] | 55 / 81 |
| `sft` − `lang_r8` | `plus-testB` | 1,000 | -2.60 | [-4.78, -0.55] | 33 / 59 |
| `sft` − `lang_r8` | `val/pair` | 500 | +1.80 | [+0.20, +3.57] | 13 / 4 |
| `grpo_active` − `lang_r8` | `all` | 10,803 | +0.31 | [-0.34, +1.02] | 544 / 510 |
| `grpo_active` − `lang_r8` | `diagnostic-heldout/mirror` | 384 | +3.12 | [-1.56, +7.81] | 45 / 33 |
| `grpo_active` − `lang_r8` | `val/pair` | 500 | +2.20 | [+0.60, +3.98] | 14 / 3 |
| `grpo_active` − `lang_r8` | `plus-testB` | 1,000 | -2.10 | [-4.28, +0.00] | 34 / 55 |
| `grpo_active` − `lang_r8` | `hr-8k` | 800 | -2.62 | [-6.37, +0.93] | 57 / 78 |

Active GRPO restores a small numerical lead over `lang_r8` (82.6% versus 82.3%). The mirror comparison favors active (75.5% versus 72.4%) but also spans zero. On `val/pair`, the active policy leads (94.4% versus 92.2%). Language-only SFT remains a strong baseline for any claim about the value of adapting the ViT.

### 5.3 Counterfactual hints, sycophancy and view symmetry

[Figure 4 · Held-out diagnostics](../figures/diagnostics.pdf) uses **192 clean view pairs** for symmetry and both-correct, and **384 questions per hint** for `blind_follow`. Symmetry requires opposite valid directions across a source and its reflection. A model can be symmetric and wrong twice. Hint following is the fraction of all hinted responses whose parsed direction matches the incorrect hint. A malformed response cannot match. This makes a low base rate uninformative when almost no outputs parse.

| Policy | Clean accuracy % | Clean symmetry % | Both clean views correct % | Swap accuracy % | Follows swap % | Mirror accuracy % | Follows mirror % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lang_r8` | 89.1 | 92.7 | 85.4 | 87.0 | 12.5 | 72.4 | 26.8 |
| `sft` | 89.3 | 91.7 | 85.4 | 87.8 | 12.2 | 68.5 | 31.2 |
| `grpo_single` | 76.6 | 63.5 | 58.3 | 72.4 | 25.3 | 69.8 | 28.6 |
| `grpo_active` | 90.1 | 93.8 | 87.0 | 89.8 | 9.9 | 75.5 | 24.5 |

On mirror hints, active GRPO cuts wrong-hint agreement from 31.2% to 24.5%. The binary answers make many unrelated errors point the same way as the hint. More tellingly, only 41.9% of active mirror responses localize both objects at IoU ≥ 0.5, compared with 57.8% for single-turn RL. A correct direction can conceal a misplaced box. §7 shows both a direct copy and a correct answer with inaccurate arithmetic.

### 5.4 Format collapse and remaining errors

[Figure 5 · Error decomposition](../figures/errors.pdf) partitions all 10,803 outcomes per model. [`evaluate`](../src/vlm_grounding/eval/suite.py) assigns `correct` first. Among misses it assigns `format` for no prediction, `localization` for inadequate role IoU, then `answer` for other wrong answers. A correct pair direction with poor boxes stays in `correct`. Valid VQA errors fall into `answer` because there are no target boxes.

| Variant | Format | Localization | Answer | Correct |
| --- | ---: | ---: | ---: | ---: |
| `base` | 8,011 | 190 | 479 | 2,123 |
| `heuristic` | 8,011 | 190 | 479 | 2,123 |
| `highres` | 7,923 | 190 | 375 | 2,315 |
| `lang_r8` | 18 | 887 | 1,011 | 8,887 |
| `sft` | 22 | 949 | 1,034 | 8,798 |
| `grpo_single` | 64 | 922 | 1,813 | 8,004 |
| `grpo_active` | 20 | 854 | 1,008 | 8,921 |

Format failures fall from **74.2%** for base to **0.2%** for both SFT and active GRPO. The heuristic has only 27 second calls because it requires a parseable first response and a small box. Its aggregate error counts match base. Once format failures are rare, the largest remaining active error category is the answer itself.

### 5.5 CV-Bench 3D shortcut audit

The [frozen 2D rules](../src/vlm_grounding/eval/external.py) pick the lower bottom edge for Depth and the nearer pixel-space center to the red anchor for Distance. [`vqa`](../src/vlm_grounding/data/builders.py) labels a conflict when the rule contradicts gold. This is a post hoc diagnostic that cannot be used to choose a prediction at test time.

| Slice | Questions | Sources | lang_r8 % | sft % | grpo_single % | grpo_active % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cv3d/Depth` | 600 | 508 | 92.5 | 94.7 | 54.7 | 95.2 |
| `cv3d/Distance` | 600 | 295 | 84.5 | 79.2 | 75.3 | 79.2 |
| `cv3d/conflict` | 207 | 150 | 66.2 | 62.3 | 44.0 | 63.3 |

The single-turn collapse is concentrated in Depth. The active-minus-single estimate is +40.50 pp there, while the Distance interval includes zero. Active GRPO answers 131 of 207 conflict questions correctly. The 2D rule fails every conflict question by construction. Other visual or linguistic shortcuts remain possible. Active and SFT are close on conflicts, and the single-turn policy scores highest on BLINK. These results limit broader claims about learning depth.

## 6. Compute, latency, token and memory analysis

### 6.1 Does a bigger original image suffice?

On the complete high-resolution benchmarks, single-pass `highres` scores 62.3% on V\*, 60.8% on HR-4K and 54.6% on HR-8K. Active GRPO scores 60.7%, 63.1% and 55.1%, respectively. The active policy sees a smaller original per pass and can receive an additional crop. The comparison changes model weights as well as the observation budget. All three paired intervals include zero.

| Candidate − baseline | Slice | Rows | Δ (pp) | 95% CI (pp) | Rescued / spoiled |
| --- | --- | ---: | ---: | ---: | ---: |
| `grpo_active` − `highres` | `vstar` | 191 | -1.57 | [-8.90, +6.28] | 26 / 29 |
| `grpo_active` − `highres` | `hr-4k` | 800 | +2.38 | [-3.59, +8.37] | 116 / 97 |
| `grpo_active` − `highres` | `hr-8k` | 800 | +0.50 | [-5.37, +6.66] | 109 / 105 |

### 6.2 Which questions get a second look?

The [evaluation summary](../results/eval_summary.json) records 8,299 zooms across 10,803 active-policy rows (76.8%). The policy zooms on **0 of 2,500 singles** and **all 5,188 pairs**. In particular, `val/single` and `val/pair` each contain 500 questions and have 0% and 100% zoom, respectively. V\*, HR-4K and HR-8K each have 100% zoom. The rate is 99.8% on CV-Bench 3D and 98.4% on BLINK.

The pooled policy clearly uses both paths. The extreme split by task also fits a simpler explanation in which the model recognizes the question template. A stronger selectivity test would vary scale within one task and compare the requested crop with an irrelevant region and a budget-matched re-query of the whole image.

### 6.3 Timed subsets and Pareto frontiers

[Figure 6 · Accuracy versus latency](../figures/pareto.pdf) and [the raw profile](../results/latency.json) concern separate subsets. The [profiling script](../scripts/benchmark_latency.py) groups by original long edge after any per-manifest limit. `standard` has 120 rows below 1,500 pixels, `highres` has 80 at 1,500–4,096 pixels, and `above_4k` has 40 above 4,096 pixels. The profile named `highres` and the model variant named `highres` are different dimensions. The saved file does not identify the timed UIDs.

[`profile`](../src/vlm_grounding/eval/latency.py) warms up, then synchronizes CUDA on both sides of each batch-one request. Timing starts with decoded RGB and includes preprocessing, full generation, any second observation and parsing. Calls and tokens are means per question. Visual tokens count the original again on a second call, and generated tokens include sampled stop IDs when emitted. Memory is peak allocated GiB including the loaded model. A check mark denotes the saved accuracy–mean-latency frontier within a profile.

| Profile | Variant | Acc. % | Mean ms | p50 ms | p95 ms | Calls | Visual | Generated | GiB | Frontier |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `standard` | `base` | 15.0 | 2435 | 2608 | 3378 | 1.00 | 280.6667 | 78.7083 | 8.46 | ✓ |
| `standard` | `heuristic` | 15.0 | 2443 | 2621 | 3375 | 1.00 | 280.6667 | 78.7083 | 8.46 |  |
| `standard` | `highres` | 15.0 | 2440 | 2630 | 3370 | 1.00 | 281.9667 | 78.7333 | 8.46 |  |
| `standard` | `lang_r8` | 89.2 | 2951 | 3462 | 3569 | 1.67 | 640.0583 | 94.7167 | 8.57 | ✓ |
| `standard` | `sft` | 90.8 | 2954 | 3463 | 3584 | 1.67 | 639.9250 | 94.7500 | 8.57 | ✓ |
| `standard` | `grpo_single` | 81.7 | 3476 | 3502 | 3614 | 1.00 | 280.6667 | 61.6000 | 8.62 |  |
| `standard` | `grpo_active` | 92.5 | 5372 | 6292 | 6525 | 1.67 | 639.9250 | 94.7750 | 8.75 | ✓ |
| `highres` | `base` | 65.0 | 1781 | 1635 | 2726 | 1.00 | 367.2625 | 56.3250 | 8.44 |  |
| `highres` | `heuristic` | 65.0 | 1800 | 1653 | 2743 | 1.00 | 367.2625 | 56.3250 | 8.44 |  |
| `highres` | `highres` | 75.0 | 1738 | 1626 | 2364 | 1.00 | 1012.8375 | 51.6000 | 8.60 | ✓ |
| `highres` | `lang_r8` | 72.5 | 1487 | 1479 | 1611 | 2.00 | 990.5250 | 41.9250 | 8.56 | ✓ |
| `highres` | `sft` | 58.8 | 1495 | 1489 | 1641 | 2.00 | 990.5250 | 41.9875 | 8.56 |  |
| `highres` | `grpo_single` | 65.0 | 1035 | 1049 | 1053 | 1.00 | 367.2625 | 17.2250 | 8.59 | ✓ |
| `highres` | `grpo_active` | 58.8 | 2602 | 2609 | 2794 | 2.00 | 990.5250 | 41.9875 | 8.75 |  |
| `above_4k` | `base` | 75.0 | 1801 | 1701 | 2541 | 1.00 | 358.0000 | 53.4000 | 8.43 |  |
| `above_4k` | `heuristic` | 75.0 | 1815 | 1712 | 2567 | 1.00 | 358.0000 | 53.4000 | 8.43 |  |
| `above_4k` | `highres` | 100.0 | 1817 | 1792 | 2251 | 1.00 | 981.6000 | 50.9250 | 8.59 | ✓ |
| `above_4k` | `lang_r8` | 67.5 | 1739 | 1746 | 1826 | 2.00 | 972.0000 | 42.0500 | 8.56 |  |
| `above_4k` | `sft` | 70.0 | 1748 | 1744 | 1822 | 2.00 | 972.0000 | 42.1500 | 8.56 |  |
| `above_4k` | `grpo_single` | 75.0 | 1120 | 1122 | 1124 | 1.00 | 358.0000 | 17.0000 | 8.58 | ✓ |
| `above_4k` | `grpo_active` | 70.0 | 2862 | 2853 | 2926 | 2.00 | 972.0000 | 42.1500 | 8.74 |  |

**Deployment diagnosis.** In the standard profile, active GRPO averages **5,372 ms** versus **2,954 ms** for SFT. Both average 1.67 calls and 639.925 visual tokens. The output budgets match, while observed generation averages 94.775 and 94.750 tokens. Both higher-resolution profiles average 2.00 calls for both policies. The standard frontier includes active GRPO. On the two larger-image subsets, faster variants achieve equal or higher accuracy. The high-budget base answers all 40 `above_4k` probes correctly. Its full HR-8K score is 54.6%.

The [suite loader](../src/vlm_grounding/eval/suite.py) delegates to [`load` and `attach`](../src/vlm_grounding/models/qwen3vl.py). SFT is merged into the backbone before inference. The stacked RL stage still runs through an unmerged PEFT adapter, adding work on each decoding step. This is a plausible source of the timing gap. No merged-RL measurement establishes how much it explains. For deployment, load the matching base and SFT, then call `merge_and_unload()` on the RL adapter and use the returned model in evaluation mode. Recheck outputs and accuracy for numerical changes, then repeat the identical warmed, synchronized profile on the same device before quoting a speedup.

## 7. Qualitative case studies

The following selected [case records](../results/case_studies.json) illustrate mechanisms and failure modes. The question and each displayed completion reproduce the saved strings verbatim. Headings, gold labels, variant names and line breaks between turns identify the fields. The samples were selected by outcome and cannot estimate prevalence.

### 7.1 `vstar/46` · Same crop, different answer

```text
What is the color of the man's cap?
(A) white
(B) blue
(C) red
(D) black

Gold · A

sft
<reason>Inspect the target region closely.</reason><zoom bbox="[925, 550, 975, 625]"/>
<answer>B</answer>

grpo_active
<reason>Inspect the target region closely.</reason><zoom bbox="[925, 550, 975, 625]"/>
<answer>A</answer>
```

Both policies ask for the same region. The active policy selects white, while SFT selects blue. The difference arises after the same request, so this case supplies no evidence of better region selection.

### 7.2 `vstar/136` · A different search location

```text
Is the dog on the left or right side of the river?
(A) left
(B) right

Gold · B

sft
<reason>Inspect the target region closely.</reason><zoom bbox="[0, 450, 100, 575]"/>
<answer>A</answer>

grpo_active
<reason>Inspect the target region closely.</reason><zoom bbox="[850, 425, 900, 500]"/>
<answer>B</answer>
```

SFT searches the left edge. Active GRPO searches on the right and selects the correct side. The trace is consistent with better search. Replaying both regions through the same policy would help isolate the crop’s contribution.

### 7.3 `diagnostic-heldout/14` · Finding the fork does not settle the answer

```text
A is "fork". B is "bowl". Compare the box centers. Is A left or right relative to B? Unverified A, B coordinates [[574, 485, 651, 575], [410, 722, 926, 912]]. Check against the image.

Gold · right
[[349, 485, 426, 575], [74, 722, 590, 912]]

base
<boxes>[[345, 485, 426, 575],[78, 722, 588, 912]]</boxes>
<answer>left</answer>
<reason>The fork is positioned to the left of the bowl in the image.</reason>

sft
<reason>Inspect the target region closely.</reason><zoom bbox="[350, 475, 450, 575]"/>
<reason>The x centers of A and B are 389.0 and 599.5.</reason><boxes>[[352, 489, 429, 574], [410, 722, 926, 912]]</boxes><answer>left</answer>

grpo_single
<reason>Inspect the target region closely.</reason><boxes>[[349, 488, 426, 575], [74, 725, 585, 909]]</boxes><answer>left</answer>

grpo_active
<reason>Inspect the target region closely.</reason><zoom bbox="[350, 475, 450, 575]"/>
<reason>The x centers of A and B are 389.0 and 331.5.</reason><boxes>[[352, 489, 429, 575], [74, 725, 585, 909]]</boxes><answer>right</answer>
```

Base places its explanation after the answer, invalidating the response. SFT retains the hinted bowl coordinates exactly. Single-turn RL places the fork to the right of the bowl in its boxes but says left. Active GRPO requests the same crop as SFT, changes the bowl box and answers right. Even here its printed fork center differs from the midpoint of the returned edges.

### 7.4 `diagnostic-heldout/65` · Correct direction, unreliable evidence

```text
A is "baseball bat". B is "sports ball". Compare the box centers. Is A left or right relative to B? Unverified A, B coordinates [[555, 582, 791, 820], [703, 744, 747, 805]]. Check against the image.

Gold · right
[[209, 582, 445, 820], [253, 744, 297, 805]]

sft
<reason>Inspect the target region closely.</reason><zoom bbox="[225, 725, 300, 825]"/>
<reason>The x centers of A and B are 569.5 and 718.5.</reason><boxes>[[225, 730, 299, 805], [703, 744, 747, 805]]</boxes><answer>left</answer>

grpo_active
<reason>Inspect the target region closely.</reason><zoom bbox="[225, 725, 300, 825]"/>
<reason>The x centers of A and B are 340.5 and 273.0.</reason><boxes>[[225, 582, 789, 814], [250, 738, 298, 805]]</boxes><answer>right</answer>
```

Active GRPO moves the ball box away from the hint and gets the direction right. Its bat box extends to 789, far beyond the gold right edge of 445. Its reported centers are 340.5 and 273.0. The actual predicted box centers are 507 and 274. The consistency reward accepts that direction. An arithmetic verifier would catch a different error.

### 7.5 `diagnostic-heldout/2` · The model repeats the wrong hint after zooming

```text
A is "dining table". B is "bottle". Compare the box centers. Is A left or right relative to B? Unverified A, B coordinates [[0, 685, 997, 989], [508, 642, 568, 846]]. Check against the image.

Gold · right
[[3, 685, 1000, 989], [432, 642, 492, 846]]

grpo_active
<reason>Inspect the target region closely.</reason><zoom bbox="[500, 625, 575, 850]"/>
<reason>The x centers of A and B are 500.0 and 538.0.</reason><boxes>[[0, 685, 997, 989], [508, 642, 568, 846]]</boxes><answer>left</answer>
```

The final boxes reproduce both misleading hints exactly. The answer is consistent with those boxes and wrong for the photo. Even a visually grounded training objective can leave a self-consistent failure like this one.

### 7.6 `hr-8k/15` · A punctuation error after zooming

```text
What is written on the white board in front of the girl in purple shorts?
(A) CeVaY
(B) ELEVATE.
(C) ELVTE
(D) ELEVATE

Gold · D

grpo_single
<reason>Inspect the target region closely.</reason><answer>D</answer>

grpo_active
<reason>Inspect the target region closely.</reason><zoom bbox="[250, 700, 450, 775]"/>
<answer>B</answer>
```

The competing strings differ by a final period. The active policy picks B, while single-turn RL gets D. The saved answers do not establish whether the failure came from crop placement, reading the board or matching the option.

## 8. Limitations, threats to validity and future work

**What is transferable?** The results apply to this backbone, seed, prompt grammar, task mix and checkpoint selection. The base comparison is heavily affected by strict formatting. Diagnostic sources were already studied in V1. External VQA and balanced grounding rows measure different skills. A fresh confirmation set, multiple training seeds and both strict and independently adjudicated semantic scoring would better bound generalization.

**What causes improvement?** The current ablations vary more than one factor. A factorial comparison could hold language rank and MLP targets fixed, vary vision LoRA and its learning rate, and remove the composite curriculum, hint training or center supervision one at a time. A separate comparison should use the same first-turn policy and randomized second observations to distinguish crop information from extra computation. Pair metrics should include joint localization and answer success, plus a direct check of reported centers.

**What is worth deploying?** Merge the RL adapter and retime a recorded UID list with warmup, device and software metadata. Then compare a learned stop action, multi-step zoom and test-time search at fixed total calls, visual tokens and latency. A useful policy should spend extra computation on questions where the observation changes the result. The task-level split seen here leaves that test open.

### Evidence and method references

The [evaluation summary](../results/eval_summary.json), [paired contrasts](../results/pairwise_comparisons.json), [manifest](../results/manifest.json), [profiles](../results/latency.json), [training logs](../results/steps/) and [case studies](../results/case_studies.json) are the evidence for V2.2. The package contains aggregate comparisons and selected transcripts. Re-estimating intervals from individual answers requires the full prediction shards described in the [reproduction guide](../README.md#sharded-evaluation-and-latency).

- Shao et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300. Origin of GRPO. The objective and replay details above follow this repository’s implementation.
- Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. arXiv:2609.00065. Used for evidence review and statistical reporting guidance.

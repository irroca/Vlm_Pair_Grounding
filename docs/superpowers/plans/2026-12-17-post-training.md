# VLM post-training implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Prepare image-disjoint grounding experiments and run active-zoom SFT, GRPO, evaluation and profiling.

**Architecture:** One manifest schema feeds demonstrations and inference. A shared two-turn protocol keeps boxes global at the evaluator boundary. The trainers share a frozen BF16 backbone and train LoRA weights.

**Tech Stack:** Python 3.12, torch 2.8.0+cu128, transformers 4.57.6, peft 0.18.1, accelerate 1.12.0, Pillow, NumPy, PyArrow. Optional matplotlib.

**Spec:** Milestones 2 and 3 in the December 17 repository request, scoped below.

## Global Constraints

- feat/vlm-post-training-v2, four L40 GPUs for later execution. CPU and mock verification only here.
- Keep CPU imports lightweight. Use PyTorch directly without TRL or vLLM.
- Resolve paths through CLI and TOML. Preserve existing manifests and historical results.

## Review Focus

- Overlapping RefCOCO+ sources must not cross evaluation split boundaries.
- A crop can omit the other role. Keep both answers in the original global frame.
- Image placeholders expand dynamically. Only sampled assistant IDs count towards RL.
- Ranks with zero reward variance must participate in synchronized updates without shrinking gradients.
- Repeated views need one source cluster, and failed predictions stay in denominators.

---

### 1. Data

- [x] Write tests/test_v2_data.py for normalized XYWH and XYXY, same-category horizontal and vertical pairs, mirrored hash exclusion, multiple-choice labels and swapped coordinate probes. Run `.venv/bin/python -m pytest tests/test_v2_data.py` for missing builders.
- [x] Implement data/builders.py, data/materialize.py and scripts/prepare_v2_data.py. Emit records with task, question, boxes, answer, image_path and source metadata. Reserve diagnostic, external and RefCOCO splits before sampling 4,000 SFT and 3,000 RL records.
- [x] Repeat the test command and check fixture counts and hashes.

### 2. Dialogue and rewards

- [x] Write tests/test_zoom.py and tests/test_rewards.py. Reject malformed zoom chains, require disjoint-box partial credit and charge 0.05 per crop. Run both modules with pytest to confirm missing APIs.
- [x] Implement data/trajectories.py and inference/active_zoom.py. Use global XYXY throughout, include the exact crop extent and original image in turn two. Implement train/rewards.py using strict parsing and averaged role scores.
- [x] Rerun both modules. Check direct, mixed-batch and failed second-turn outputs.

### 3. Model and training

- [x] Add tests/test_training.py for target selection, masked observations, frozen SFT reference, asymmetric clipping, KL and active-only scaling. Run that file with pytest and confirm failures.
- [x] Implement models/qwen3vl.py, train/{common,sft,grpo}.py and scripts/train_{sft,grpo}.py with configs/{sft_coldstart,grpo_single_turn,grpo_active_zoom,ablation_lang_r8}.toml. Merge SFT before attaching fresh LoRA, score sampled IDs per turn and normalize by global active groups.
- [x] Run the module again and check both CLI help paths.

### 4. Evaluation and release checks

- [x] Write tests/test_v2_eval.py for paired deltas, mirror symmetry, conflict slices and latency dominance. Run with pytest and confirm missing entry points.
- [x] Implement eval/{suite,latency}.py, viz/plots.py, scripts/{eval_suite,benchmark_latency,make_figures}.py and configs/eval_suite.toml. Document commands and limits.
- [x] Run Ruff check and format check, unittest discovery and full pytest. Inspect git status and report CPU evidence separately from pending GPU execution.

## Verification on December 17, 2026

Ruff lint and formatting passed. The minimal environment skipped six optional tests. With cached CPU dependencies enabled, unittest ran 83 tests and pytest passed 90 tests plus 2,001 subtests with zero skips. The tests used fixtures, a tiny random Qwen3-VL and a mock policy under Accelerate. GPU training, server cache preparation, live benchmark downloads and hardware timing remain for the server run.

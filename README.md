# VLM grounding and post-training diagnostics

This repository provides CPU tools for evaluating spatial grounding with **Qwen3-VL-4B-Instruct**. The original paired-object study asks whether changing an image changes the predicted boxes and the verbal answer consistently. The [historical evidence](#historical-evidence) includes the protocols and metrics for all four stages.

Milestones 2 and 3 add [data preparation, active zoom, training and evaluation](docs/post-training.md). The new experiments have CPU and mock tests. The historical tables contain no v2 training or inference measurements.

## Quick start

Use Python 3.11 or newer. NumPy and Pillow are the only required dependencies for the core CPU utilities.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
ruff check .
python -m unittest discover -s tests -v
python -m pytest -q
```

The checks run offline after installation. With NumPy and Pillow already available, `PYTHONPATH=src python -m unittest discover -s tests -v` also works without installing the package. Pytest additionally runs the standalone downloader tests. CI covers Python 3.11 and 3.12.

## Try a frozen example

Run this from the repository root. The calculation uses the archived Stage 4 example and requires no images or model weights.

```python
from vlm_grounding.geometry import relation
from vlm_grounding.parsing import parse
from vlm_grounding.utils.io import read_json

case = read_json("legacy/stage4/results/demo.json")
answer, a, b, strict = parse(case["raw"])
print(answer, relation(a, b), strict)
```

[The baseline TOML](configs/baseline.toml) records model and data paths, crop settings and resampling defaults. Read it with `tomllib.load` on a binary file. Paths are relative to the repository root.

## Shared library

| Module | Contract |
| --- | --- |
| [geometry](src/vlm_grounding/geometry.py) | Ordered XYXY edges in [0, 1000], normalized independently per axis. IoU and GIoU return zero on invalid predictions. A tied or missing center yields no direction. |
| [parsing](src/vlm_grounding/parsing.py) | Paired strict credit requires ordered A, B and answer keys, distinct integer boxes and a lowercase direction. Lenient extraction retains usable fields. Duplicate keys and nonfinite values are rejected. |
| [data.dedup](src/vlm_grounding/data/dedup.py) | Share one `new_seen()` index across splits. Check source ID, encoded bytes and the smaller of two dimension-prefixed RGB SHA-256 digests for original and mirrored views. |
| [eval.bootstrap](src/vlm_grounding/eval/bootstrap.py) | Pass aligned candidate and baseline scores, source IDs and optional strata. Resample whole sources within each stratum. Intervals use the row mean in original units and two-sided Bonferroni tails. |
| [eval.external](src/vlm_grounding/eval/external.py) | Join raw A/B responses by question ID. Invalid responses count as misses. CV-Bench 3D uses source-image clusters and a 2D shortcut audit. BLINK uses labeled Relative Depth validation rows. |
| [viz.gallery](src/vlm_grounding/viz/gallery.py) | Render local images, reference and predicted boxes, group filters, search and raw responses into one self-contained HTML file. |
| [utils](src/vlm_grounding/utils/) | UTF-8 JSON, streaming JSONL and SHA-256 over unmodified bytes. |

### Crop and restore

`aspect_preserving_crop_window(box, width, height)` returns integer pixel edges for Pillow. It shifts square windows away from boundaries and retains a rectangle when the target exceeds the image's short side. Pass the window to `crop_image(image, window, max_side=384)`. Only the long edge is fixed. Map normalized crop predictions back with `restore_box(local_box, window, width, height)`. Restoration uses the actual pixel bounds without intermediate rounding.

`parse_action` accepts one turn such as `<zoom bbox="[100,200,500,600]"/>` or `<answer>[10,20,100,120]</answer>`. It returns an action and payload, or `None` for ambiguous or malformed turns.

### Inspect a split

`python standalone/fetch.py all --list` reads the [pinned public inventory](standalone/public.jsonl) without network access. Use `python standalone/fetch.py images` to restore the public images when needed. The downloader preserves historical image paths and checks their original digests.

```python
from itertools import islice
from pathlib import Path

from vlm_grounding.utils.io import read_jsonl
from vlm_grounding.viz.gallery import render_gallery

cases = [
    {**row, "image": Path("data/images") / f"{row['id']}.jpg",
     "question": f"A = {row['a']}, B = {row['b']}"}
    for row in islice(read_jsonl("data/val.jsonl"), 12)
]
Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/val.html").write_text(render_gallery(cases), encoding="utf-8")
```

Add `pred_a`, `pred_b` and `raw` to compare predictions. Single-target records use `gt` and `pred`. Supply trusted local image paths. For mirrored cases, set `flip=True` and provide boxes in mirrored coordinates.

## Historical evidence

| Study | Protocol and findings | Frozen metrics |
| --- | --- | --- |
| 1 · Paired grounding | [Original study](legacy/README.md) | [Main](legacy/results/metrics.json) · [Held out](legacy/results/heldout_metrics.json) · [Shortcut audit](legacy/results/cvbench_shortcuts.json) |
| 2 · Supervision and routing | [Protocol](legacy/stage2/protocol.md) | [Development](legacy/stage2/results/dev-metrics.json) · [Holdout](legacy/stage2/results/hold-metrics.json) |
| 3 · Direction and consistency | [Protocol](legacy/stage3/protocol.md) | [Test](legacy/stage3/results/metrics.json) · [Confirmation](legacy/stage3/confirm/metrics.json) |
| 4 · Selective relocalization | [Protocol](legacy/stage4/protocol.md) | [Test](legacy/stage4/results/metrics-test.json) · [Confirmation](legacy/stage4/results/metrics-confirm.json) |

Stage 4 used a fixed square resize and rounded restored coordinates. Its confirmation intervals included zero for all three primary comparisons. The historical metrics describe that original protocol. The new crop implementation has no GPU results in this release.

The archive is reference material outside the installed package, lint targets and active test discovery. The original standalone instructions and checksum lists refer to the complete tree at `255472c`. Ten archived JSON summaries omit the top-level predictions array. Stage 2 and 3 preparation defaults now use relative source paths. The [archive tests](tests/test_archive.py) check retained evidence against the original inventory and match the 2,520 split sources to the public image manifest.

For full replay, extract the original snapshot into a separate directory. This restores the adapters, raw runs, logs, HTML galleries and reports with their historical paths.

```bash
snapshot=$(mktemp -d)
git archive 255472c | tar -x -C "$snapshot"
(cd "$snapshot" && python -B standalone/verify.py --files-only)
```

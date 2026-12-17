"""Offline CPU audit. From the project root run python -B -m stage4.verify."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from stage4 import metrics, policy, prepare, timing
from stage4.core import OUT, ROOT, SEEDS, original
from task import load_jsonl, score, view

DEVELOPMENT = {
    "fit": (Path("data/val.jsonl"), 256),
    "hold": (Path("stage2/data/holdout.jsonl"), 280),
    "dev": (Path("stage3/data/test.jsonl"), 256),
}


def verify_digest_list(manifest):
    """Check all twelve frozen entries, catching truncation and duplicates."""
    paths = set()
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = Path(name)
        if path in paths or prepare.sha(path) != expected:
            raise ValueError(f"{manifest}: duplicate or changed file {path}")
        paths.add(path)
    if len(paths) != 12:
        raise ValueError(f"Incomplete digest list: {manifest}")
    return paths


def check_development():
    """Rebuild every prior baseline response from the ordered source manifest."""
    count = 0
    for split, (manifest, n) in DEVELOPMENT.items():
        sources = load_jsonl(manifest)
        if len(sources) != n or len({s["id"] for s in sources}) != n:
            raise ValueError(f"Unexpected source count or duplicate in {manifest}")
        views = [view(src, flip) for src in sources for flip in (False, True)]
        reference = None
        for seed in SEEDS:
            path = original(split, seed)
            outputs = load_jsonl(path)
            for src, rec in zip(views, outputs, strict=True):
                expected = score(src, "grounded", rec["raw"])
                for key, value in expected.items():
                    if rec[key] != value:
                        raise ValueError(
                            f"{path}: changed {key} at {src['id']}, flip={src['flip']}"
                        )
                if rec["budget"] != 384 or not 64 <= rec["visual_tokens"] <= 384:
                    raise ValueError(f"Unexpected visual budget in {path}")
            tokens = [r["visual_tokens"] for r in outputs]
            if tokens[::2] != tokens[1::2] or (
                reference is not None and tokens != reference
            ):
                raise ValueError(
                    f"Different token counts across views or seeds in {path}"
                )
            reference = tokens
            count += len(outputs)
    # develop() joins each fitted response to its saved crop, validates the
    # role and window, decodes local_raw, and fits both rankers again.
    fitted, summaries = policy.develop()
    saved = policy.load()
    if not policy.close(fitted, saved):
        raise ValueError("Recomputed gate or rankers differ from policy.json")
    if not policy.close(summaries, json.loads((OUT / "development.json").read_text())):
        raise ValueError("Recomputed development results differ from development.json")
    print(
        f"Verified {count:,} prior predictions and crops, policy and development scores"
    )
    return saved


def run_tests():
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=0).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun < 22:
        raise RuntimeError(
            f"Expected at least 22 passing stage 4 tests\n{log.getvalue()}"
        )
    print(f"Passed {result.testsRun} stage 4 tests")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O because the evaluation uses assertions")
    inputs = ROOT / "inputs.sha256"
    if inputs not in verify_digest_list(ROOT / "frozen.sha256"):
        raise ValueError("The frozen digest list does not cover inputs.sha256")
    verify_digest_list(inputs)
    print("Verified inputs.sha256 and frozen.sha256")
    prepare.check(ROOT / "data")
    model = check_development()
    for split in ("test", "confirm"):
        with redirect_stdout(io.StringIO()):
            metrics.run(split, check=True)
        print(f"Verified {split} predictions, decisions, metrics and paired intervals")
    report = json.loads((OUT / "timing.json").read_text())
    timing.check(report, model)
    print(f"Verified {len(report['records'])} timed requests and their summary")
    run_tests()


if __name__ == "__main__":
    main()

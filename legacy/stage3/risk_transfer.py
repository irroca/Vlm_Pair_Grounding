"""Apply frozen stage-two error detectors to stage-three parent generations only."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from stage3.risk import METHODS, OUT, SEEDS, evaluate
from task import load_jsonl


def verified(path, manifest):
    entries = [line.split(maxsplit=1) for line in manifest.read_text().splitlines()]
    expected = [digest for digest, filename in entries if filename == str(path)]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected != [digest]:
        raise ValueError(f"Failed frozen checksum: {path}")
    return digest


def run():
    weights = OUT / "risk_weights.json"
    test = Path("stage3/data/test.jsonl")
    weight_sha = verified(weights, OUT / "risk_freeze.sha256")
    test_sha = verified(test, OUT / "protocol.sha256")
    frozen = json.loads(weights.read_text())
    if set(frozen) != {str(s) for s in SEEDS}:
        raise ValueError("Frozen regression seeds do not match")
    models = {s: frozen[str(s)] for s in SEEDS}
    rows = load_jsonl(test)
    if Counter(r["group"] for r in rows) != {"near": 128, "far": 128}:
        raise ValueError("Expected 128 near and 128 far source images")
    # All 256 sources are from val2017. Bootstrap within the two gap strata.
    sources = [dict(r, source_split="val2017") for r in rows]
    paths = {s: OUT / f"free-parent-s{s}.jsonl" for s in SEEDS}
    report, predictions = evaluate(models, sources, paths)
    report.update(
        weights_sha256=weight_sha,
        test_sha256=test_sha,
        images=len(sources),
        strata=["near", "far"],
        predictions=predictions,
    )
    return report


if __name__ == "__main__":
    result = run()
    (OUT / "risk_transfer.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for method in METHODS:
        print(
            method, {k: round(v["mean"], 5) for k, v in result["mean"][method].items()}
        )
    for reference, contrast in result["paired_minus"].items():
        print(
            "paired minus",
            reference,
            "AUROC",
            contrast["auc"],
            "risk80",
            contrast["risk80"],
        )

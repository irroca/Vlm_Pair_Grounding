"""Build the v2 manifests from configured local sources and optional downloads."""

import argparse
from pathlib import Path

from vlm_grounding.data.materialize import prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refcoco-dir", type=Path, required=True)
    parser.add_argument(
        "--train-hashes", type=Path, help="JSON mapping of image IDs to expected SHA-256"
    )
    parser.add_argument("--image-zip", dest="image_zips", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, default=Path("data/v2"))
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Verify existing evaluation manifests and rebuild only training splits.",
    )
    parser.add_argument("--per-image", type=int, default=6, help="Training tasks per source")
    for key in ("diagnostic", "external"):
        parser.add_argument(f"--{key}-dir", type=Path, default=Path("data"))
    for key in ("fetch-benchmarks", "download-missing"):
        parser.add_argument("--" + key, action="store_true")
    for key, n in dict(workers=8, sft_size=4000, rl_size=3000, eval_size=1000, seed=42).items():
        parser.add_argument("--" + key.replace("_", "-"), default=n, type=int)
    report = prepare(**vars(parser.parse_args(argv)))
    print({k: v for k, v in report.items() if k != "reserved"})
    if any(report["counts"][k] < v for k, v in report["requested"].items()):
        parser.error(
            "Insufficient distinct examples. Check source coverage or use --download-missing."
        )


if __name__ == "__main__":
    main()

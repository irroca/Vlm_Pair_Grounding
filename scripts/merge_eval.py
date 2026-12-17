"""Merge disjoint prediction shards and variants with paired comparisons to one baseline."""

import argparse
import tomllib
from pathlib import Path

from vlm_grounding.eval.suite import merge
from vlm_grounding.utils.io import read_json, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", nargs="+", type=Path, help="Reports including every shard of each variant"
    )
    parser.add_argument("--baseline", default="base")
    parser.add_argument("--config", type=Path, default=Path("configs/eval_suite.toml"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    cfg = tomllib.loads(args.config.read_text())
    report = merge(map(read_json, args.inputs), args.baseline, **cfg.get("bootstrap", {}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)


if __name__ == "__main__":
    main()

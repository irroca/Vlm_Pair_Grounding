import argparse
from pathlib import Path

from vlm_grounding.utils.io import read_json, read_jsonl
from vlm_grounding.viz.plots import render


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", nargs="+", type=Path, default=[])
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--latency", type=Path)
    parser.add_argument("--pairwise", type=Path, help="Paired bootstrap comparisons JSON")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    render(
        args.out,
        {path.parent.name: list(read_jsonl(path)) for path in args.steps},
        read_json(args.evaluation) if args.evaluation else {},
        read_json(args.latency) if args.latency else {},
        pairwise=read_json(args.pairwise) if args.pairwise else None,
    )


if __name__ == "__main__":
    main()

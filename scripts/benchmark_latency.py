"""Compare batch-one accuracy, token usage, memory and wall-clock latency."""

from collections import defaultdict

from vlm_grounding.eval import latency, suite
from vlm_grounding.utils.io import write_json


def main(argv=None, *, factory=suite.load_generator):
    args, cfg, rows = suite.arguments(argv, latency=True)
    cuda = None
    if factory is suite.load_generator:
        from torch import cuda
    groups = defaultdict(list)
    for r in rows:
        size = max(r["width"], r["height"])
        groups["standard" if size < 1500 else "highres" if size <= 4096 else "above_4k"].append(r)
    report = {}
    for name, opts, generate in suite.variants(args, cfg, factory):
        for group, subset in groups.items():
            points = report.setdefault(group, {"points": []})["points"]
            points.append(
                dict(
                    variant=name,
                    **latency.profile(subset, generate, opts["mode"], args.warmup, cuda),
                )
            )
            report[group]["frontier"] = latency.frontier(points)
        write_json(args.out, report)
        del generate


if __name__ == "__main__":
    main()

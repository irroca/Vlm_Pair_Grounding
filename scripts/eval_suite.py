"""Evaluate each variant against the first selected checkpoint."""

from vlm_grounding.eval import suite
from vlm_grounding.utils.io import write_json


def main(argv=None, *, factory=suite.load_generator):
    args, cfg, rows = suite.arguments(argv)
    report = {}
    baseline = None
    for name, opts, generate in suite.variants(args, cfg, factory):
        predictions = suite.evaluate(rows, generate, opts["mode"], args.batch_size)
        metrics = suite.summarize(predictions, baseline, **cfg.get("bootstrap", {}))
        report[name] = dict(options=opts, metrics=metrics, predictions=predictions)
        if args.shard:
            report[name]["shard"] = args.shard
        if baseline is None:
            baseline = predictions
        write_json(args.out, report)
        del generate


if __name__ == "__main__":
    main()

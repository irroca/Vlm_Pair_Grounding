"""Offline reproduction of the training checks, scoring, intervals, timing and BLINK."""

import json
import math
from pathlib import Path

from external import parse_answer
from stage2 import check_inputs, cost, intervene, metrics, timing
from task import load_jsonl, score, view

R = Path("stage2/results")


def verify_checkpoints():
    hashes = check_inputs.read_hashes(R / "adapters.sha256")
    assert len(hashes) == 4
    for name in metrics.FITS:
        record = json.loads((R / f"train-{name}.json").read_text())
        file = Path("stage2/runs") / name / "adapter/adapter_model.safetensors"
        assert hashes[str(file)] == record["adapter_sha"]
        if file.exists():
            assert check_inputs.sha(file) == record["adapter_sha"]
    print("All four adapter fingerprints match the training records")


def verify_blink():
    baseline = json.loads(Path("results/blink-sft.json").read_text())
    expected = {(r["idx"], r["mode"]): r for r in baseline["predictions"]}
    assert len(expected) == 248
    for name in metrics.FITS:
        data = json.loads((R / f"blink-{name}.json").read_text())
        assert data["data_sha256"] == baseline["data_sha256"]
        assert Path(data["adapter"]).parent.name == name
        assert (
            len(data["predictions"])
            == len({(r["idx"], r["mode"]) for r in data["predictions"]})
            == 248
        )
        for r in data["predictions"]:
            origin = expected[r["idx"], r["mode"]]
            assert all(r[k] == origin[k] for k in ("prompt", "gold", "visual_tokens"))
            assert r["answer"] == parse_answer(r["raw"]) and r["correct"] == (
                r["answer"] == r["gold"]
            )
        for mode in ["direct", "blind"]:
            rows = [r for r in data["predictions"] if r["mode"] == mode]
            stats = data["metrics"][mode]
            assert stats["n"] == len(rows) == 124
            assert stats["correct"] == sum(r["correct"] for r in rows)
            assert stats["invalid"] == sum(r["answer"] is None for r in rows)
            assert math.isclose(stats["accuracy"], stats["correct"] / 124)
        print(
            name,
            "BLINK direct / blind",
            *(data["metrics"][m]["correct"] for m in ["direct", "blind"]),
        )


def compare_natural_outputs(phase):
    """When both methods' generated centers imply a wrong direction, can they correct it?"""
    manifest = "data/val.jsonl" if phase == "dev" else "stage2/data/holdout.jsonl"
    sources = load_jsonl(manifest)
    for seed in metrics.SEEDS:
        groups = [
            metrics.ordered(R / f"{phase}-w{w}-s{seed}.jsonl", sources, 384)
            for w in [1, 16]
        ]
        pairs = [
            (a, b)
            for a, b in zip(*groups, strict=True)
            if all(r["geom"] is not None and r["geom"] != r["gold"] for r in [a, b])
        ]
        counts = [
            sum(r["answer"] == r["gold"] for r in rows)
            for rows in zip(*pairs, strict=True)
        ]
        print(
            phase,
            seed,
            "both geometries wrong",
            len(pairs),
            "correct answers w1 and w16",
            counts,
        )


def verify_inference():
    for phase, n in [("dev", 512), ("hold", 560)]:
        report = metrics.evaluate(phase, R)
        assert report == json.loads((R / f"{phase}-metrics.json").read_text())
        for m in (
            metrics.FITS
            if phase == "dev"
            else metrics.FITS + ["sft96", "sft224", "sft384", "base"]
        ):
            stats = json.loads((R / f"{phase}-{m}.stats.json").read_text())["grounded"]
            assert (
                stats["generations"] == n
                and stats["seconds"] > 0
                and stats["peak_allocated_gib"] > 0
            )
        print(phase, "predictions rescored and intervals checked")
        compare_natural_outputs(phase)
    assert intervene.summary(R) == json.loads((R / "probe-metrics.json").read_text())
    for name in metrics.FITS + ["sft"]:
        for r in load_jsonl(R / f"probe-{name}.jsonl"):
            if r["top_id"] in (2359, 1291):
                assert r["top_label"] == ("left" if r["top_id"] == 2359 else "right")
                assert r["left"] == r["right"] or (r["left"] > r["right"]) == (
                    r["top_id"] == 2359
                )
    print("Probe identities, prefixes and aggregate metrics checked")


def check_online(records):
    sources = load_jsonl("stage2/data/holdout.jsonl")
    table = {r["id"]: r for r in sources}
    preds = {}
    for m in ["low", "mid", "high"]:
        b = timing.BUDGETS[m]
        rows = metrics.ordered(R / f"hold-sft{b}.jsonl", sources, b)
        preds[m] = {(r["id"], r["flip"]): r for r in rows}
    for mode in timing.MODES:
        answer_changes = budget_changes = 0
        for r in records:
            if r["mode"] != mode:
                continue
            key = (r["id"], r["flip"])
            which = mode
            if mode == "route":
                which = "high" if metrics.escalate(preds["low"][key]) else "low"
            ref = preds[which][key]
            last = r["calls"][-1]
            live = score(view(table[key[0]], key[1]), "grounded", last["raw"])
            budget_changes += int(ref["budget"] != last["budget"])
            answer_changes += int(live["answer"] != ref["answer"])
        print(
            mode,
            "batch size sensitivity, answer / budget changes",
            answer_changes,
            budget_changes,
        )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    check_inputs.check_training(check_inputs.check_data())
    verify_checkpoints()
    verify_inference()
    assert cost.evaluate(R) == json.loads((R / "cost.json").read_text())
    verify_blink()
    t = json.loads((R / "timing.json").read_text())
    check_online(t["records"])
    assert timing.summarize(t["records"]) == t["summary"]
    assert t["batch"] == 1 and len(t["other_gpu_mib"]) == 57
    print(
        "All 224 live requests checked, including rerun decisions, token costs and latency"
    )


if __name__ == "__main__":
    main()

"""Offline integrity checks for the first study. No model, dataset, or GPU required."""

import json
import math
import tempfile
import subprocess
import sys
from pathlib import Path

from task import load_jsonl, reward, score, view

D = Path("data")
R = Path("results")


def verify_table(manifest, table, methods):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "metrics.json"
        subprocess.run(
            [
                sys.executable,
                "analyze.py",
                "--data",
                str(manifest),
                "--out",
                str(out),
                *(str(R / f"{name}.jsonl") for name in methods),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        actual = json.loads(out.read_text())
        expected = json.loads((R / table).read_text())
        assert actual == expected, table
    print(table, "matches re-scored completions and bootstrap intervals")


def training():
    sources = {r["id"]: r for r in load_jsonl(D / "train.jsonl")[128:160]}
    order = None
    for name in ("answer", "joint", "consistent"):
        stats = json.loads((R / f"train-{name}.json").read_text())
        outputs = load_jsonl(R / f"rollouts-{name}.jsonl")
        assert len(outputs) == 256 and len(stats["steps"]) == 16
        groups = []
        for i in range(0, len(outputs), 4):
            group = outputs[i : i + 4]
            first = group[0]
            row = view(sources[first["id"]], first["flip"])
            groups.append((row["id"], row["flip"]))
            for r in group:
                assert (r["id"], r["flip"]) == groups[-1]
                fresh = score(row, "grounded", r["raw"])
                assert all(r[k] == v for k, v in fresh.items())
                assert all(
                    reward(fresh, k) == r["rewards"][k]
                    for k in ("answer", "joint", "consistent")
                )
        if order is None:
            order = groups
        assert order == groups and len(set(groups)) == 64
        for i, step in enumerate(stats["steps"]):
            batch = outputs[i * 16 : i * 16 + 16]
            values = [r["rewards"][name] for r in batch]
            active = sum(len(set(values[j : j + 4])) > 1 for j in range(0, 16, 4))
            assert active == step["active_groups"]
            assert math.isclose(sum(values) / 16, step["reward"], abs_tol=1e-6)
            assert (step.get("grad_norm", 0) > 0) == bool(active)
        assert stats["optimizer_steps"] == sum(
            s["active_groups"] > 0 for s in stats["steps"]
        )
        print(name, "rewards, group composition and update counts verified")


def external():
    ref = json.loads((R / "cvbench_shortcuts.json").read_text())
    conflicts = set(ref["overall"]["conflict_idx"])
    for dataset, models, n in [
        ("cv", ["base", "sft", "joint"], 1200),
        ("blink", ["base", "sft"], 124),
    ]:
        seen = {}
        for name in models:
            f = json.loads((R / f"{dataset}-{name}.json").read_text())
            assert len(f["predictions"]) == 2 * n
            for mode in ["blind", "direct"]:
                rows = [r for r in f["predictions"] if r["mode"] == mode]
                assert len(rows) == len({r["idx"] for r in rows}) == n
                for r in rows:
                    assert r["correct"] == (r["answer"] == r["gold"])
                    assert seen.setdefault(r["idx"], r["gold"]) == r["gold"]
                    if dataset == "cv":
                        assert (
                            r["conflict"]
                            == (r["idx"] in conflicts)
                            == (r["shortcut"] != r["gold"])
                        )
                m = f["metrics"][mode]
                if dataset == "cv":
                    for task in ["all", "Depth", "Distance"]:
                        for key in ["all", "agree", "conflict"]:
                            x = [
                                r
                                for r in rows
                                if (task == "all" or r["task"] == task)
                                and (
                                    key == "all" or r["conflict"] == (key == "conflict")
                                )
                            ]
                            g = m["groups"][task][key]
                            assert (g["n"], g["correct"], g["images"]) == (
                                len(x),
                                sum(r["correct"] for r in x),
                                len({r["source_filename"] for r in x}),
                            )
                    m = m["summary"]
                assert m["correct"] == sum(r["correct"] for r in rows)
            assert len(seen) == n
        print(dataset, "all conditions have matching labels and sample counts")
    controls = json.loads((R / "distance_controls.json").read_text())
    for key, g in controls["groups"].items():
        rows = [
            r
            for r in controls["rows"]
            if key == "all" or r["conflict"] == (key == "conflict")
        ]
        assert len(rows) == g["n"]
        for cond, m in g["metrics"].items():
            assert sum(r["scores"][cond] for r in rows) == m["correct"]
    print("Distance controls verified")


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for verification.")
    assert load_jsonl(D / "heldout.jsonl") == load_jsonl(
        D / "testA.jsonl"
    ) + load_jsonl(D / "testB.jsonl")
    verify_table(
        D / "val.jsonl",
        "metrics.json",
        ["base", "sft", "answer", "joint", "consistent", "base96", "sft96", "joint96"],
    )
    verify_table(D / "heldout.jsonl", "heldout_metrics.json", ["heldout"])
    training()
    external()


if __name__ == "__main__":
    main()

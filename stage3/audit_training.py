"""Replay training order, binary CE, action rewards and active groups from logs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from stage3.shared import DATA, LABELS, NAMES, OUT, adapter, digest, manifest, schedule


def audit(name, parents, require_weights):
    arm, seed = name.split("-s")
    start = adapter("parent-s" + seed) / "adapter_model.safetensors"
    loc = adapter(name)
    report = json.loads((loc.parent / "train.json").read_text())
    cfg = report["config"]
    assert cfg["name"] == name and cfg["init_sha"] == parents[str(start)]
    assert cfg["train_sha"] == digest(DATA / "train.jsonl")
    assert cfg["seed"] == int(seed) and cfg["direction_ids"] == [2359, 1291]
    assert cfg["budget"] == 384 and cfg["batch"] == 4 and cfg["examples"] == 512
    assert cfg["group"] == (8 if arm == "grpo" else 0) and cfg["lr"] == 1e-5
    assert report["trainable"] == 5898240 and len(report["steps"]) == 128
    expected = schedule(manifest("train"), int(seed), arm)
    order = [(r["id"], r["flip"]) for r, _ in expected]
    assert cfg["order_sha"] == hashlib.sha256(json.dumps(order).encode()).hexdigest()
    weight = loc / "adapter_model.safetensors"
    if require_weights or weight.exists():
        assert report["adapter_sha"] == digest(weight)
    ce, prob, norms, scores, active = [], [], [], [], []
    for i, step in enumerate(report["steps"]):
        items = [
            [r["id"], r["flip"], k, r["gold"]] for r, k in expected[4 * i : 4 * i + 4]
        ]
        assert step["step"] == i + 1 and step["items"] == items
        x = np.array(step["logit_pairs"])
        gold = np.array([LABELS.index(a[-1]) for a in items])
        assert x.shape == (4, 2) and np.all(np.isfinite(x))
        loss = np.logaddexp(x[:, 0], x[:, 1]) - x[np.arange(4), gold]
        assert np.isclose(step["ce"], loss.mean(), rtol=2e-6, atol=2e-6)
        ce.append(float(loss.mean()))
        prob.extend(np.exp(-loss))
        norms.append(step["grad_norm"])
        if arm == "grpo":
            draws = np.asarray(step["actions"])
            assert draws.shape == (4, 8) and np.isin(draws, [0, 1]).all()
            reward = draws == gold[:, None]
            assert step["sample_reward"] == reward.mean()
            assert step["active"] == int((reward.std(1) > 0).sum())
            assert step["updated"] == (step["active"] > 0)
            if not step["updated"]:
                assert step["grad_norm"] == 0
            scores.append(step["sample_reward"])
            active.append(step["active"])
        else:
            assert step["updated"]
    updates = sum(s["updated"] for s in report["steps"])
    assert updates == report["optimizer_steps"] and np.all(np.isfinite(norms))
    return {
        "steps": updates,
        "batches": len(ce),
        "clipped": int((np.array(norms) > 1).sum()),
        "peak_gib": report["peak_allocated_gib"],
        "seconds": report["elapsed"],
        "mean_nll": float(np.mean(ce)),
        "mean_p_gold": float(np.mean(prob)),
        "first32_nll": float(np.mean(ce[:32])),
        "last32_nll": float(np.mean(ce[-32:])),
        "rollouts": len(scores) * 4 * 8,
        "active_groups": sum(active),
        "sample_reward": float(np.mean(scores)) if scores else None,
        "order_sha": cfg["order_sha"],
        "adapter_sha": report["adapter_sha"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--require-weights", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    parents = {
        path: h
        for h, path in (
            line.split()
            for line in Path("stage2/results/adapters.sha256").read_text().splitlines()
        )
    }
    result = {n: audit(n, parents, args.require_weights) for n in NAMES[2:]}
    assert len({d["adapter_sha"] for d in result.values()}) == 6
    for s in ("42", "123"):
        assert (
            len(
                {
                    d["order_sha"]
                    for name, d in result.items()
                    if name.endswith("-s" + s)
                }
            )
            == 1
        )
    dest = OUT / "training.json"
    if args.check:
        stored = json.loads(dest.read_text())
        for name, d in result.items():
            assert stored[name].keys() == d.keys()
            for k, v in d.items():
                ref = stored[name][k]
                assert (
                    np.isclose(ref, v, rtol=1e-9, atol=1e-9)
                    if isinstance(v, float)
                    else v == ref
                )
    else:
        with dest.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    for n, d in result.items():
        print(
            n,
            {
                k: round(v, 4) if isinstance(v, float) else v
                for k, v in d.items()
                if "sha" not in k
            },
        )


if __name__ == "__main__":
    main()

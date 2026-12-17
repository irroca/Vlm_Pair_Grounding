"""Vector figures from saved telemetry and paired evaluation reports."""

from pathlib import Path

import numpy as np

COLORS = ["#006E80", "#C7572E", "#635398", "#C09320", "#46764E", "#8E3D66", "#394754"]


def render(out: Path, steps: dict, evaluation: dict, latency: dict):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Figure generation requires matplotlib. Install the plots extra.") from exc
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.prop_cycle": plt.cycler(color=COLORS),
            "axes.axisbelow": True,
        }
    ):

        def save(fig, name):
            fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.2, 2.5))
        ax.set_axis_off()
        nodes = [
            (0.1, 0.5, "Global image\n+ query"),
            (0.35, 0.5, "Turn 1\nQwen3-VL"),
            (0.61, 0.8, "Direct answer"),
            (0.61, 0.2, "Zoom request\n512 px crop"),
            (0.89, 0.2, "Turn 2\nGlobal boxes"),
            (0.89, 0.8, "Final answer"),
        ]
        for i, (x, y, text) in enumerate(nodes):
            ax.text(
                x,
                y,
                text,
                ha="center",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=.65",
                    fc="#EDF5F5" if i != 3 else "#FCEFE8",
                    ec=COLORS[int(i == 3)],
                ),
            )
        for i, j in [(0, 1), (1, 2), (1, 3), (2, 5), (3, 4), (4, 5)]:
            ax.annotate(
                "",
                nodes[j][:2],
                nodes[i][:2],
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="#394754",
                    shrinkA=31 if i != 4 else 19,
                    shrinkB=34 if i != 4 else 16,
                ),
            )
        save(fig, "architecture")
        if steps:
            keys = [
                k
                for k in ["loss", "reward_total", "zoom_rate", "kl"]
                if any(k in r for rows in steps.values() for r in rows)
            ]
            fig, axes = plt.subplots(
                1,
                len(keys),
                figsize=(max(4, 3 * len(keys)), 2.6),
                squeeze=False,
                layout="constrained",
            )
            for ax, k in zip(axes[0], keys, strict=True):
                for name, rows in steps.items():
                    points = [(r["step"], r[k]) for r in rows if k in r]
                    if points:
                        ax.plot(
                            *zip(*points, strict=True),
                            label=name,
                            lw=1.1,
                            marker="." if len(points) == 1 else None,
                        )
                ax.set(xlabel="Training step", ylabel=k.replace("_", " ").capitalize())
                ax.grid(axis="y", alpha=0.2)
                ax.legend(frameon=False)
            save(fig, "training")
        if latency:
            fig, axes = plt.subplots(
                1, len(latency), figsize=(4 * len(latency), 3), squeeze=False, layout="constrained"
            )
            for ax, (group, data) in zip(axes[0], latency.items(), strict=True):
                pts = data["frontier"]
                ax.plot(
                    [r["mean_ms"] for r in pts],
                    [100 * r["accuracy"] for r in pts],
                    color=COLORS[0],
                    lw=1,
                )
                for r in data["points"]:
                    xy = (r["mean_ms"], 100 * r["accuracy"])
                    ax.scatter(*xy, s=25)
                    ax.annotate(
                        r["variant"], xy, xytext=(3, 4), textcoords="offset points", fontsize=8
                    )
                ax.set(title=group, xlabel="Mean latency (ms)", ylabel="Accuracy (%)")
                ax.margins(0.25)
            save(fig, "pareto")
        if evaluation:
            names = list(evaluation)
            fig, ax = plt.subplots(figsize=(6, 3))
            bottom = np.zeros(len(names))
            for kind in ("format", "localization", "answer"):
                errors = [r["metrics"]["all"]["errors"] for r in evaluation.values()]
                heights = np.array([100 * e.get(kind, 0) / sum(e.values()) for e in errors])
                ax.bar(names, heights, bottom=bottom, label=kind.capitalize())
                bottom += heights
            ax.set_ylabel("Share of questions (%)")
            ax.tick_params(axis="x", rotation=25)
            ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1))
            save(fig, "errors")
            fig, ax = plt.subplots(figsize=(7, 3))
            keys = [
                ("clean", "symmetry"),
                ("clean", "both_correct"),
                ("swap", "blind_follow"),
                ("mirror", "blind_follow"),
            ]
            for i, name in enumerate(names):
                values = []
                for probe, k in keys:
                    rows = [
                        r
                        for label, r in evaluation[name]["metrics"].items()
                        if label.endswith("/" + probe) and k in r
                    ]
                    values.append(100 * np.mean([r[k] for r in rows]) if rows else np.nan)
                ax.bar(
                    np.arange(4) + ((i + 0.5) / len(names) - 0.5) * 0.8,
                    values,
                    0.8 / len(names),
                    label=name,
                )
            ax.set_xticks(range(4), ["Symmetry", "Both correct", "Follows swap", "Follows mirror"])
            ax.set(ylabel="Split mean (%)", ylim=(0, 100))
            ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1))
            save(fig, "diagnostics")

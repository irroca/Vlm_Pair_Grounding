"""Editable vector figures from saved telemetry and paired evaluation reports."""

from pathlib import Path

import numpy as np

from .architecture import architecture

INK = "#203247"
MUTED = "#506275"
COLORS = {
    "base": MUTED,
    "heuristic": "#E69F00",
    "highres": "#56B4E9",
    "lang_r8": "#009E73",
    "sft": "#0072B2",
    "grpo_single": "#AB588C",
    "grpo_active": "#D55E00",
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.edgecolor": "#A5B2BE",
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "grid.color": "#DFE6EB",
    "grid.linewidth": 0.7,
    "legend.frameon": False,
    "legend.fontsize": 9,
}


def render(out: Path, steps: dict, evaluation: dict, latency: dict, pairwise: dict | None = None):
    """Render available reports, omitting the paired panel when no contrasts are supplied."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Figure generation requires matplotlib. Install the plots extra.") from exc

    def save(fig, name):
        try:
            fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.12)
        finally:
            plt.close(fig)

    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        save(architecture(plt), "architecture")
        if steps:
            save(_training(plt, steps), "training")
        if latency:
            save(_pareto(plt, latency), "pareto")
        if evaluation:
            save(_errors(plt, evaluation), "errors")
            save(_diagnostics(plt, evaluation), "diagnostics")
            save(_benchmarks(plt, evaluation, pairwise), "benchmarks")


def _ordered(data, order):
    """Keep the paper's order and append any custom variants."""
    return [k for k in order if k in data] + [k for k in data if k not in order]


def _with_count(title, rows):
    counts = {row.get("n") for row in rows}
    if len(counts) == 1 and None not in counts:
        return f"{title} (n = {counts.pop():,})"
    return title


def _moving_average(values, window=25):
    """Trailing mean, using the available steps during warm-up."""
    sums = np.cumsum(np.r_[0.0, values])
    end = np.arange(1, len(sums))
    start = np.maximum(0, end - window)
    return (sums[end] - sums[start]) / (end - start)


def _training(plt, steps):
    panels = [
        ("loss", "(a) SFT Cross-Entropy Loss", "Cross-entropy"),
        ("reward_total", "(b) GRPO Total Reward", "Total reward"),
        ("zoom_rate", "(c) Active Zoom Rate", "Zoom rate"),
        ("kl", "(d) Policy KL Divergence", "KL divergence"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.9))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.13, hspace=0.65, wspace=0.23)
    for ax, (key, title, label) in zip(axes.flat, panels, strict=True):
        names = ("sft", "lang_r8") if key == "loss" else ("grpo_single", "grpo_active")
        for name in names:
            rows = steps.get(name, [])
            points = [(r["step"], r[key]) for r in rows if key in r]
            if not points:
                continue
            x, y = zip(*points, strict=True)
            legend = name
            if key == "loss":
                val = next((r["val_loss"] for r in reversed(rows) if "val_loss" in r), None)
                if val is not None:
                    legend += f" (val {val:.3f})"
            ax.plot(x, y, color=COLORS[name], alpha=0.20, lw=0.5)
            dashed = name in ("lang_r8", "grpo_single")
            ax.plot(
                x,
                _moving_average(y),
                color=COLORS[name],
                lw=2.0,
                ls="--" if dashed else "-",
                zorder=4 if dashed else 3,
                marker="o" if len(x) == 1 else None,
                label=legend,
            )
        ax.set_title(title, pad=24)
        if not ax.lines:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No matching telemetry", ha="center", color=MUTED)
            continue
        ax.set(xlabel="Training step", ylabel=label)
        ax.margins(x=0.015)
        ax.grid(axis="y")
        ax.legend(ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1), borderaxespad=0.15)
    fig.text(
        0.535,
        0.02,
        "Faint traces show individual steps. Bold curves show 25-step trailing means.",
        ha="center",
        color=MUTED,
        fontsize=9,
    )
    return fig


BUCKETS = {"standard": "Standard", "highres": "High-Res V*/4K", "above_4k": "Above-4K"}
# Offsets in points fan out near-ties without moving their measured coordinates.
OFFSETS = {
    "standard": {
        "base": (-8, -15),
        "highres": (12, -16),
        "heuristic": (19, 5),
        "lang_r8": (-13, 10),
        "sft": (10, 15),
        "grpo_single": (12, -14),
        "grpo_active": (-9, 15),
    },
    "highres": {
        "base": (-13, 11),
        "heuristic": (15, 9),
        "highres": (12, 11),
        "lang_r8": (-9, 15),
        "sft": (11, -12),
        "grpo_single": (10, -15),
        "grpo_active": (-11, 17),
    },
    "above_4k": {
        "base": (-13, 12),
        "heuristic": (15, 12),
        "highres": (11, 5),
        "lang_r8": (-12, -12),
        "sft": (13, -9),
        "grpo_single": (2, -11),
        "grpo_active": (-12, -12),
    },
}


def _pareto(plt, latency):
    groups = _ordered(latency, BUCKETS)
    fig, axes = plt.subplots(1, len(groups), figsize=(4.25 * len(groups), 3.8), squeeze=False)
    fig.subplots_adjust(left=0.065, right=0.99, wspace=0.23, bottom=0.29)
    for ax, group in zip(axes[0], groups, strict=True):
        data = latency[group]
        frontier = data["frontier"]
        ax.plot(
            [p["mean_ms"] for p in frontier],
            [100 * p["accuracy"] for p in frontier],
            color="#7996AA",
            lw=1.3,
        )
        for point in data["points"]:
            name = point["variant"]
            xy = point["mean_ms"], 100 * point["accuracy"]
            dx, dy = OFFSETS.get(group, {}).get(name, (8, 9))
            size = {"base": 100, "highres": 56, "heuristic": 22}.get(name, 48)
            ax.scatter(*xy, s=size, color=COLORS.get(name, MUTED), ec="white", lw=0.7, zorder=3)
            ax.annotate(
                name,
                xy,
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=9,
                ha="left" if dx > 0 else "right",
                va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkB=4),
            )
        ax.set_title(_with_count(BUCKETS.get(group, group), data["points"]), pad=10)
        ax.set_xlabel("Mean latency (ms)")
        ax.locator_params(axis="both", nbins=5)
        ax.margins(x=0.20, y=0.21)
        ax.grid(axis="y")
    axes[0, 0].set_ylabel("Accuracy (%)")
    calls = [
        f"{p['calls']:.2f}"
        for g in groups
        for p in latency[g]["points"]
        if p["variant"] == "grpo_active" and "calls" in p
    ]
    if calls:
        counts = " / ".join(calls)
        fig.text(
            0.52,
            0.04,
            "Wall-clock latency for grpo_active includes an unmerged stacked PEFT adapter.\n"
            f"The policy averaged {counts} calls per query (left to right) with the same "
            "token budget as merged sft.",
            ha="center",
            color=MUTED,
            fontsize=9,
        )
    return fig


def _errors(plt, evaluation):
    """Keep even sub-percent categories readable beside the stacked error bars."""
    order = ("base", "highres", "heuristic", "grpo_single", "sft", "lang_r8", "grpo_active")
    names = _ordered(evaluation, order)
    rows = [evaluation[name]["metrics"]["all"] for name in names]
    fig, (ax, table) = plt.subplots(1, 2, figsize=(9.4, 3.45), width_ratios=(1.4, 1), sharey=True)
    fig.subplots_adjust(left=0.12, right=0.99, wspace=0.07, top=0.76, bottom=0.17)
    fig.suptitle(_with_count("Outcome Error Decomposition", rows), weight="bold")
    y = np.arange(len(names))
    ax.set_yticks(y, names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlabel("Share of all questions (%)")
    ax.tick_params(axis="y", length=0, pad=7)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    table.set_axis_off()
    table.set_xlim(-0.6, 3.4)
    header = table.get_xaxis_transform()
    left = np.zeros(len(rows))
    for i, kind in enumerate(("format", "localization", "answer", "total")):
        if kind != "total":
            color = ("#0072B2", "#E69F00", "#009E73")[i]
            values = np.array(
                [100 * r["errors"].get(kind, 0) / sum(r["errors"].values()) for r in rows]
            )
            ax.barh(y, values, height=0.6, left=left, color=color)
            left += values
            table.plot(
                [i - 0.23, i + 0.23],
                [1.02, 1.02],
                lw=2.5,
                color=color,
                transform=header,
                clip_on=False,
            )
        else:
            values = left
        table.text(
            i, 1.07, kind.capitalize(), ha="center", weight="bold", fontsize=9, transform=header
        )
        for j, value in enumerate(values):
            table.text(
                i,
                j,
                f"{value:.1f}%",
                ha="center",
                va="center",
                weight="bold" if kind == "total" else "normal",
                fontsize=9,
            )
    return fig


def _diagnostics(plt, evaluation):
    """Use one diagnostic cohort throughout, including for legacy split names."""
    names = _ordered(evaluation, COLORS)
    metrics = [evaluation[name]["metrics"] for name in names]
    prefixes = {
        key.rsplit("/", 1)[0]
        for report in metrics
        for key in report
        if key.endswith(("/clean", "/swap", "/mirror"))
    }
    prefix = next(
        (p for p in ("diagnostic-heldout", "diagnostic-val") if p in prefixes),
        min(prefixes, default="diag"),
    )
    title = "Counterfactual Diagnostics"
    if prefix == "diagnostic-heldout":
        title = "Held-Out " + title
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9))
    fig.subplots_adjust(left=0.066, right=0.99, top=0.74, wspace=0.18)
    fig.suptitle(_with_count(title, [m.get(prefix, {}) for m in metrics]), weight="bold")
    panels = [
        (
            "Clean view pairs (%)",
            ["Clean symmetry", "Both views correct"],
            [("clean", "symmetry"), ("clean", "both_correct")],
        ),
        (
            "Hinted questions (%)",
            ["Follows swap hint", "Follows mirror hint"],
            [("swap", "blind_follow"), ("mirror", "blind_follow")],
        ),
    ]
    width = 0.90 / len(names)
    for ax, (unit, labels, fields) in zip(axes, panels, strict=True):
        for i, (name, report) in enumerate(zip(names, metrics, strict=True)):
            values = [100 * report.get(f"{prefix}/{p}", {}).get(k, np.nan) for p, k in fields]
            x = np.arange(2) + (i - (len(names) - 1) / 2) * width
            bars = ax.bar(x, values, width * 0.88, color=COLORS.get(name, MUTED), label=name)
            ax.bar_label(
                bars, labels=[f"{v:.1f}" if v > 0 else "" for v in values], padding=3, fontsize=8
            )
        ax.set_xticks([0, 1], labels)
        ax.set_ylabel(unit)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.margins(x=0.02, y=0.14)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncols=len(names),
        bbox_to_anchor=(0.5, 0.90),
        handlelength=1.2,
        columnspacing=1.5,
    )
    return fig


BENCHMARKS = {
    "val": "RefCOCO val",
    "testA": "RefCOCO testA",
    "testB": "RefCOCO testB",
    "plus-testA": "RefCOCO+ testA",
    "plus-testB": "RefCOCO+ testB",
    "diagnostic-heldout": "Held-out diagnostic",
    "cv3d": "CV-Bench 3D",
    "blink": "BLINK",
    "vstar": "V*",
    "hr-4k": "HR-4K",
    "hr-8k": "HR-8K",
    "all": "Overall",
}
CONTRASTS = {
    "all": "Overall",
    "val/pair": "Val pair",
    "diagnostic-heldout/swap": "Held-out swap",
    "diagnostic-heldout/mirror": "Held-out mirror",
    **{k: BENCHMARKS[k] for k in ("vstar", "hr-4k", "hr-8k", "cv3d")},
}


def _accuracy_grid(ax, evaluation):
    """Give each score a fixed 0–100 color scale and an explicit value."""
    names = [n for n in COLORS if n in evaluation and n != "heuristic"] or list(evaluation)
    reports = [evaluation[n]["metrics"] for n in names]
    keys = [k for k in BENCHMARKS if any(k in r for r in reports)]
    values = np.array([[100 * r.get(k, {}).get("accuracy", np.nan) for r in reports] for k in keys])
    ax.pcolormesh(values, cmap="Blues", vmin=0, vmax=100, edgecolors="white", lw=1.3)
    for (i, j), value in np.ndenumerate(values):
        ax.text(
            j + 0.5,
            i + 0.5,
            f"{value:.1f}" if np.isfinite(value) else "–",
            ha="center",
            va="center",
            color="white" if value >= 70 else "#041020",
            weight="bold" if keys[i] == "all" else "normal",
        )
    ax.set_xticks(np.arange(len(names)) + 0.5, names)
    ax.set_yticks(np.arange(len(keys)) + 0.5, [BENCHMARKS[k] for k in keys])
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    if "all" in keys:
        ax.get_yticklabels()[-1].set_weight("bold")
        if all("diagnostic-val" in report for report in reports):
            ax.set_xlabel(
                "Overall pools all questions, including the diagnostic validation split.",
                labelpad=10,
                fontsize=9,
                color=MUTED,
            )
    if "grpo_active" in names:
        ax.get_xticklabels()[names.index("grpo_active")].set_weight("bold")


def _paired_deltas(ax, pairs, keys):
    """Draw the saved paired intervals in percentage points, without re-estimating them."""
    for j in range(0, len(keys), 2):
        ax.axhspan(j - 0.5, j + 0.5, color="#F3F6F9", zorder=-1)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    for i, (baseline, report) in enumerate(pairs.items()):
        indices = [j for j, key in enumerate(keys) if "delta" in report.get(key, {})]
        if not indices:
            continue
        deltas = [report[keys[j]]["delta"] for j in indices]
        means = 100 * np.array([d["mean"] for d in deltas])
        low, high = 100 * np.array([d["ci"] for d in deltas]).T
        ax.errorbar(
            means,
            np.array(indices) + (i - 0.5) * 0.36,
            xerr=[means - low, high - means],
            fmt=("o", "D")[i],
            color=COLORS[baseline],
            ms=5,
            capsize=3,
            lw=1.6,
            label=f"grpo_active − {baseline}",
        )
    ax.set_yticks(range(len(keys)), [CONTRASTS[k] for k in keys])
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.set_xlabel("Accuracy difference (percentage points)")
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncols=2,
        columnspacing=1.1,
        handlelength=1.2,
        borderaxespad=0.2,
    )


def _benchmarks(plt, evaluation, pairwise):
    pairs = {b: (pairwise or {}).get(f"grpo_active_vs_{b}", {}) for b in ("sft", "grpo_single")}
    keys = [k for k in CONTRASTS if any("delta" in r.get(k, {}) for r in pairs.values())]
    if keys:
        fig, (grid, forest) = plt.subplots(1, 2, figsize=(13.1, 5.25), width_ratios=(1.25, 1))
        fig.subplots_adjust(left=0.12, right=0.985, top=0.83, bottom=0.14, wspace=0.33)
        _paired_deltas(forest, pairs, keys)
        forest.set_title("(b) Source-Clustered Paired Bootstrap (95% CI)", pad=25)
    else:
        fig, grid = plt.subplots(figsize=(8, 5.25))
    _accuracy_grid(grid, evaluation)
    grid.set_title(("(a) " if keys else "") + "Multi-Benchmark Accuracy (%)", pad=11)
    return fig

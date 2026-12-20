"""Editable vector diagram of V2.2 inference and post-training."""


def architecture(plt):
    """Draw the two learned routes and their training objectives in point coordinates."""
    from matplotlib.patches import FancyBboxPatch

    width, height = 690, 336
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    blue, orange, green = "#00669F", "#AD4700", "#007658"
    slate, neutral = "#53667A", "#F0F4F8"

    def panel(x, y, w, h, fill):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=6", fc=fill, ec="none")
        )

    def label(x, y, text, *, size=10.5, bold=False, color=None, align="center"):
        ax.text(
            x,
            y,
            text,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            linespacing=1.42,
        )

    def arrow(start, end, color=slate):
        ax.annotate(
            "",
            end,
            start,
            arrowprops=dict(
                arrowstyle="-|>", lw=1.3, color=color, shrinkA=0, shrinkB=0, mutation_scale=11
            ),
        )

    def node(x, y, w, fill, title, detail, color=None):
        panel(x, y, w, 72, fill)
        label(x + w / 2, y + 17, title, size=12, bold=True, color=color)
        label(x + w / 2, y + 47, detail)

    label(0, 10, "V2.2   Spatial grounding with active zoom", size=13, bold=True, align="left")
    label(width, 10, "VQA returns <answer> only.", color=slate, align="right")
    node(0, 30, 212, neutral, "Global image + query", "Single · Pair · VQA\nCounterfactual hint")
    arrow((217, 66), (240, 66))
    routing = "Qwen3-VL-4B\nLearned bimodal routing"
    node(245, 30, 166, "#E4F2FB", "Turn 1 policy", routing, blue)
    arrow((416, 66), (439, 66), blue)
    direct = "Clear single target\nGlobal <boxes> + <answer>"
    node(444, 30, 246, "#E4F2FB", "Direct path", direct, blue)

    arrow((328, 106), (328, 123), orange)
    panel(0, 127, width, 94, "#FFF2E7")
    label(15, 144, "Active-zoom path", size=12, bold=True, color=orange, align="left")
    cues = (
        "Target area < 4.5%  ·  Same-category pair  ·  Long edge ≥ 1,500 px"
        "  ·  Counterfactual probe"
    )
    label(width - 15, 144, cues, align="right")
    ax.plot([15, width - 15], [159, 159], color="#EBD0B8", lw=0.8)
    for x, step, detail in [
        (75, "Zoom request", '<zoom bbox="…"/>'),
        (220, "512 px crop", "Preserve aspect ratio"),
        (366, "Turn 2", "Global image + crop"),
        (568, "Pair center arithmetic in <reason>", "Global <boxes> + <answer>"),
    ]:
        label(x, 179, step, bold=True)
        label(x, 201, detail)
    arrow((137, 189), (155, 189), orange)
    arrow((285, 189), (303, 189), orange)
    arrow((428, 189), (446, 189), orange)

    label(0, 244, "Post-training objectives", size=13, bold=True, align="left")
    mask = "Only assistant tokens\ncontribute to the loss."
    node(0, 264, 212, "#E4F5F0", "Stage 1  ·  Masked CoT SFT", mask, green)
    arrow((217, 300), (240, 300), green)
    panel(245, 264, 445, 72, "#E4F5F0")
    label(467, 281, "Stage 2  ·  Multi-turn GRPO", bold=True, color=green, size=12)
    reward = (
        r"$R = 0.2\,R_{\mathrm{fmt}} + 1.0\,R_{\mathrm{loc}} + 1.0\,R_{\mathrm{ans}}"
        r" + 0.80\,R_{\mathrm{consist}} - 0.08\,I_{\mathrm{zoom}}$"
    )
    label(467, 302, reward, size=12)
    label(467, 322, "Disable the GRPO adapter to recover the frozen SFT reference.")
    return fig

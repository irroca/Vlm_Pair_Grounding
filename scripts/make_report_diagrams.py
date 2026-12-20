"""Generate concise Chinese PNG diagrams and core result charts for docs/REPORT.md."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from vlm_grounding.utils.io import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"

# Palette (colorblind-safe Okabe-Ito inspired)
C_INK = "#1E293B"
C_MUTED = "#475569"
C_GRID = "#CBD5E1"
C_BASE = "#64748B"
C_SINGLE = "#A8557A"
C_SFT = "#0072B2"
C_ACTIVE = "#D55E00"
C_TEAL = "#009E73"
C_RED = "#C0392B"
C_BG_BLUE = "#EFF6FF"
C_BG_ORANGE = "#FFF7ED"
C_BG_TEAL = "#ECFDF5"
C_BG_GRAY = "#F8FAFC"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
        }
    )


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.4,
    radius: float = 0.015,
    zorder: int = 2,
) -> None:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = C_MUTED,
    lw: float = 1.8,
    ls: str = "-",
) -> None:
    ax.annotate(
        "",
        xy=p1,
        xytext=p0,
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.32",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=2,
            shrinkB=2,
        ),
        zorder=4,
    )


def _draw_scene(ax: plt.Axes, x: float, y: float, w: float, h: float, mode: str) -> None:
    """Mini normalized [0,1000] schematic of real case diagnostic-heldout/14."""
    _box(ax, x, y, w, h, "#FFFFFF", "#94A3B8", lw=1.0, radius=0.006, zorder=3)

    def rect(b: list[int], fc: str, ec: str, ls: str = "-", lw: float = 1.2) -> None:
        rx = x + b[0] / 1000.0 * w
        ry = y + (1.0 - b[3] / 1000.0) * h
        rw = (b[2] - b[0]) / 1000.0 * w
        rh = (b[3] - b[1]) / 1000.0 * h
        ax.add_patch(
            mpatches.Rectangle(
                (rx, ry), rw, rh, facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw, zorder=5
            )
        )

    fork = [352, 489, 429, 575]
    wrong_bowl = [410, 722, 926, 912]
    true_bowl = [74, 725, 585, 909]
    crop = [350, 475, 450, 575]

    if mode == "input":
        rect(wrong_bowl, "#FEE2E2", C_RED, ls="--", lw=1.2)
        rect(true_bowl, "#E2E8F0", "#94A3B8", ls=":", lw=1.0)
        rect(fork, "#DBEAFE", C_SFT, ls="-", lw=1.2)
        ax.text(
            x + 0.39 * w,
            y + 0.56 * h,
            "叉子 A",
            fontsize=6.5,
            color=C_SFT,
            ha="center",
            weight="bold",
            zorder=6,
        )
        ax.text(
            x + 0.67 * w,
            y + 0.16 * h,
            "误导碗框",
            fontsize=6.2,
            color=C_RED,
            ha="center",
            zorder=6,
        )
    elif mode == "crop":
        rect(true_bowl, "#F1F5F9", "#CBD5E1", ls=":", lw=0.9)
        rect(fork, "#DBEAFE", C_SFT, ls="-", lw=1.2)
        rect(crop, "#FFEDD5", C_ACTIVE, ls="--", lw=1.6)
        ax.text(
            x + 0.40 * w,
            y + 0.60 * h,
            "裁剪窗",
            fontsize=6.5,
            color=C_ACTIVE,
            ha="center",
            weight="bold",
            zorder=6,
        )
    elif mode == "result":
        rect(wrong_bowl, "none", "#FCA5A5", ls="--", lw=0.9)
        rect(true_bowl, "#D1FAE5", C_TEAL, ls="-", lw=1.4)
        rect(fork, "#DBEAFE", C_SFT, ls="-", lw=1.4)
        ax.text(
            x + 0.33 * w,
            y + 0.15 * h,
            "修正碗框 B",
            fontsize=6.5,
            color=C_TEAL,
            ha="center",
            weight="bold",
            zorder=6,
        )
        ax.text(
            x + 0.39 * w,
            y + 0.58 * h,
            "A",
            fontsize=6.5,
            color=C_SFT,
            ha="center",
            weight="bold",
            zorder=6,
        )


def make_method_overview() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=240)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.955,
        "双路径主动放大如何修正“看框说反”与错误坐标误导",
        ha="center",
        va="center",
        fontsize=15.5,
        weight="bold",
        color=C_INK,
    )
    ax.text(
        0.5,
        0.905,
        "示例来自真实留出题 diagnostic-heldout/14（叉子 A 实际在碗 B 右侧，提示夹带水平镜像错误坐标）",
        ha="center",
        va="center",
        fontsize=9.5,
        color=C_MUTED,
    )

    # Top band: Existing baselines failing
    _box(ax, 0.03, 0.58, 0.94, 0.275, C_BG_GRAY, "#CBD5E1", lw=1.1, radius=0.018, zorder=1)
    ax.text(
        0.05,
        0.822,
        "现有常见方案的典型失效",
        fontsize=11,
        weight="bold",
        color=C_MUTED,
        va="center",
    )

    cards = [
        (
            0.05,
            "未微调底座 (base)",
            "#F1F5F9",
            C_BASE,
            "先输出 <answer> 后写解释\n触发严格协议拒收",
            "结果：格式失败（全集占 74.2%）",
        ),
        (
            0.36,
            "仅做 SFT (sft)",
            "#EFF6FF",
            C_SFT,
            "请求了相同的裁剪窗口，但\n仍保留错误碗框 [410, 722, 926, 912]",
            "结果：错答 left（镜像盲从 31.2%）",
        ),
        (
            0.67,
            "禁用放大 RL (grpo_single)",
            "#FDF2F8",
            C_SINGLE,
            "两个框其实都找对了：\nxA=387.5 > xB=329.5",
            "结果：框对答反说 left（一致率 79.0%）",
        ),
    ]
    for cx, title, fc, ec, body, foot in cards:
        _box(ax, cx, 0.605, 0.28, 0.185, fc, ec, lw=1.3, radius=0.014, zorder=2)
        ax.text(
            cx + 0.14, 0.758, title, ha="center", va="center", fontsize=10, weight="bold", color=ec
        )
        ax.text(
            cx + 0.14,
            0.695,
            body,
            ha="center",
            va="center",
            fontsize=8.4,
            color=C_INK,
            linespacing=1.35,
        )
        ax.text(
            cx + 0.14,
            0.629,
            foot,
            ha="center",
            va="center",
            fontsize=8.2,
            weight="bold",
            color=C_RED,
        )

    # Bottom band: Our method (active zoom 2-turn)
    _box(ax, 0.03, 0.06, 0.94, 0.465, C_BG_ORANGE, "#FDBA74", lw=1.4, radius=0.018, zorder=1)
    ax.text(
        0.05,
        0.488,
        "我们的方法：主动放大双轮推理（grpo_active）",
        fontsize=11.5,
        weight="bold",
        color=C_ACTIVE,
        va="center",
    )
    ax.text(
        0.95,
        0.488,
        "清晰单目标走直答路径（0% 放大）；难题/双目标走下述双轮路径",
        fontsize=8.6,
        color=C_MUTED,
        ha="right",
        va="center",
    )

    # Step 1: Input
    _box(ax, 0.05, 0.11, 0.20, 0.34, "#FFFFFF", C_SFT, lw=1.3, radius=0.014)
    ax.text(0.15, 0.422, "① Turn 1 输入", ha="center", fontsize=10, weight="bold", color=C_SFT)
    _draw_scene(ax, 0.075, 0.215, 0.15, 0.18, "input")
    ax.text(
        0.15,
        0.16,
        "原图 + 问题 + 误导坐标\n模型自主判断是否放大",
        ha="center",
        va="center",
        fontsize=8.1,
        color=C_INK,
        linespacing=1.3,
    )

    _arrow(ax, (0.255, 0.28), (0.285, 0.28), C_ACTIVE)

    # Step 2: Zoom request & crop
    _box(ax, 0.29, 0.11, 0.20, 0.34, "#FFFFFF", C_ACTIVE, lw=1.3, radius=0.014)
    ax.text(
        0.39, 0.422, "② 请求并局部放大", ha="center", fontsize=10, weight="bold", color=C_ACTIVE
    )
    _draw_scene(ax, 0.315, 0.215, 0.15, 0.18, "crop")
    ax.text(
        0.39,
        0.16,
        "保持宽高比裁剪，长边 512 px\n附带真实像素范围描述",
        ha="center",
        va="center",
        fontsize=8.1,
        color=C_INK,
        linespacing=1.3,
    )

    _arrow(ax, (0.495, 0.28), (0.525, 0.28), C_ACTIVE)

    # Step 3: Turn 2 Global + Crop reasoning
    _box(ax, 0.53, 0.11, 0.205, 0.34, "#FFFFFF", C_TEAL, lw=1.3, radius=0.014)
    ax.text(
        0.632, 0.422, "③ Turn 2 双视图重判", ha="center", fontsize=10, weight="bold", color=C_TEAL
    )
    _draw_scene(ax, 0.557, 0.215, 0.15, 0.18, "result")
    ax.text(
        0.632,
        0.16,
        "原图 + 局部图联合输入\n直接输出原图归一化双框",
        ha="center",
        va="center",
        fontsize=8.1,
        color=C_INK,
        linespacing=1.3,
    )

    _arrow(ax, (0.74, 0.28), (0.768, 0.28), C_TEAL)

    # Step 4: Output
    _box(ax, 0.773, 0.11, 0.177, 0.34, C_BG_TEAL, C_TEAL, lw=1.5, radius=0.014)
    ax.text(0.861, 0.422, "④ 最终输出", ha="center", fontsize=10, weight="bold", color=C_TEAL)
    ax.text(
        0.861,
        0.288,
        "碗框修正回\n[74, 725, 585, 909]\n\n中心比较:\n389.0 > 331.5\n\n<answer>right</answer>",
        ha="center",
        va="center",
        fontsize=8.0,
        color=C_INK,
        linespacing=1.35,
    )
    ax.text(
        0.861,
        0.135,
        "修正成功",
        ha="center",
        va="center",
        fontsize=9.2,
        weight="bold",
        color=C_TEAL,
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(OUT / "method_overview.png", dpi=240)
    plt.close(fig)


def make_training_objective() -> None:
    fig = plt.figure(figsize=(11.5, 4.6), dpi=240)
    ax = fig.add_axes([0.0, 0.0, 0.67, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.text(
        0.5,
        0.935,
        "训练数据课程、两阶段后训练与可验证奖励目标",
        ha="center",
        va="center",
        fontsize=15.0,
        weight="bold",
        color=C_INK,
    )

    # Stage A: Data curriculum
    _box(ax, 0.03, 0.10, 0.34, 0.74, C_BG_BLUE, "#93C5FD", lw=1.2, radius=0.02, zorder=1)
    ax.text(
        0.20,
        0.79,
        "① 训练数据课程（零测试泄露）",
        ha="center",
        fontsize=10.5,
        weight="bold",
        color=C_SFT,
    )
    # 2x2 mini-grid drawing
    gx, gy, gs = 0.075, 0.52, 0.115
    colors_g = ["#BFDBFE", "#FDE68A", "#BBF7D0", "#FED7AA"]
    labels_g = ["图1", "图2", "图3", "目标象限"]
    for idx in range(4):
        col, row = idx % 2, 1 - idx // 2
        px = gx + col * (gs + 0.01)
        py = gy + row * (gs * 0.78 + 0.01)
        _box(ax, px, py, gs, gs * 0.78, colors_g[idx], "#475569", lw=0.9, radius=0.006, zorder=2)
        ax.text(
            px + gs / 2,
            py + gs * 0.39,
            labels_g[idx],
            ha="center",
            va="center",
            fontsize=7.3,
            color=C_INK,
            weight="bold" if idx == 3 else "normal",
        )
    ax.text(
        0.20,
        0.475,
        "池内 2×2 四宫格拼接（1920×1440）\n配额：SFT 25% · RL 35%",
        ha="center",
        va="center",
        fontsize=8.2,
        color=C_INK,
        linespacing=1.35,
    )
    _box(ax, 0.065, 0.305, 0.27, 0.105, "#FFFFFF", C_SFT, lw=1.0, radius=0.01)
    ax.text(
        0.20,
        0.357,
        "双目标题约 15% 转为\n随机选项顺序 VQA",
        ha="center",
        va="center",
        fontsize=8.1,
        color=C_INK,
        linespacing=1.3,
    )
    _box(ax, 0.065, 0.155, 0.27, 0.115, "#FEF2F2", C_RED, lw=1.0, radius=0.01)
    ax.text(
        0.20,
        0.212,
        "其余 RL 双目标约 40% 注入\nswap / mirror 错误坐标提示",
        ha="center",
        va="center",
        fontsize=8.1,
        color=C_RED,
        weight="bold",
        linespacing=1.3,
    )

    _arrow(ax, (0.378, 0.47), (0.422, 0.47), C_SFT)

    # Stage B: Two-stage training + disable_adapter
    _box(ax, 0.43, 0.10, 0.54, 0.74, C_BG_TEAL, "#6EE7B7", lw=1.2, radius=0.02, zorder=1)
    ax.text(
        0.70,
        0.79,
        "② 两阶段训练与零额外显存参考策略",
        ha="center",
        fontsize=10.5,
        weight="bold",
        color=C_TEAL,
    )

    _box(ax, 0.47, 0.585, 0.46, 0.15, "#FFFFFF", C_SFT, lw=1.2, radius=0.012)
    ax.text(
        0.70,
        0.695,
        "Stage 1 · 尺度感知双路径 SFT（Masked CoT）",
        ha="center",
        va="center",
        fontsize=9.2,
        weight="bold",
        color=C_SFT,
    )
    ax.text(
        0.70,
        0.632,
        "仅监督助手回复 token；清晰单目标直答，\n小目标 / 同类 / 大图 / 反事实示范裁剪",
        ha="center",
        va="center",
        fontsize=8.0,
        color=C_INK,
        linespacing=1.3,
    )

    _arrow(ax, (0.70, 0.578), (0.70, 0.525), C_TEAL)
    ax.text(
        0.72,
        0.553,
        "merge_and_unload()",
        ha="left",
        va="center",
        fontsize=7.3,
        color=C_MUTED,
        style="italic",
    )

    _box(ax, 0.47, 0.305, 0.46, 0.21, "#FFFFFF", C_ACTIVE, lw=1.3, radius=0.012)
    ax.text(
        0.70,
        0.475,
        "Stage 2 · 多轮 GRPO（G = 8, β = 0.05, lr = 5e-6）",
        ha="center",
        va="center",
        fontsize=9.2,
        weight="bold",
        color=C_ACTIVE,
    )
    ax.text(
        0.70,
        0.405,
        "采样 8 条双轮轨迹 → 按组内回报归一化优势 A\n逐轮用真实采样 token ID 条件回放（含 EOS）",
        ha="center",
        va="center",
        fontsize=8.0,
        color=C_INK,
        linespacing=1.32,
    )
    ax.text(
        0.70,
        0.335,
        "双轮总助手 token 平均归一化 + DDP 非空组加权",
        ha="center",
        va="center",
        fontsize=7.7,
        color=C_TEAL,
        weight="bold",
    )

    _arrow(ax, (0.70, 0.298), (0.70, 0.250), C_BASE, ls="--")
    _box(ax, 0.495, 0.14, 0.41, 0.102, "#F1F5F9", C_BASE, lw=1.1, radius=0.01)
    ax.text(
        0.70,
        0.191,
        "参考策略：no_grad + disable_adapter()\n共享已合并 SFT 底座，零额外权重显存",
        ha="center",
        va="center",
        fontsize=8.0,
        color=C_INK,
        linespacing=1.3,
    )

    # Stage C: Reward weights bar chart (right axis)
    axr = fig.add_axes([0.695, 0.19, 0.275, 0.56])
    labels = [
        "放大成本\n($I_{zoom}$)",
        "格式合法\n($R_{fmt}$)",
        "框答一致\n($R_{consist}$)",
        "定位质量\n($R_{loc}$)",
        "答案正确\n($R_{ans}$)",
    ]
    weights = [-0.08, 0.20, 0.80, 1.00, 1.00]
    cols = [C_RED, C_BASE, C_ACTIVE, C_SFT, C_TEAL]
    y_pos = np.arange(len(labels))
    bars = axr.barh(y_pos, weights, color=cols, height=0.58, edgecolor="none", zorder=3)
    axr.axvline(0, color=C_INK, lw=0.9, zorder=4)
    axr.set_yticks(y_pos)
    axr.set_yticklabels(labels, fontsize=8.4, color=C_INK)
    axr.set_xlim(-0.30, 1.28)
    axr.set_xticks([0.0, 0.5, 1.0])
    axr.tick_params(axis="x", labelsize=8.0, colors=C_MUTED)
    axr.grid(axis="x", color=C_GRID, lw=0.6, alpha=0.7, zorder=0)
    axr.spines["top"].set_visible(False)
    axr.spines["right"].set_visible(False)
    axr.set_title("③ 五项可验证奖励权重", fontsize=10.5, weight="bold", color=C_INK, pad=12)
    for bar, w in zip(bars, weights, strict=True):
        if w >= 0:
            axr.text(
                w + 0.03,
                bar.get_y() + bar.get_height() / 2,
                f"+{w:.2f}",
                va="center",
                ha="left",
                fontsize=8.2,
                weight="bold",
                color=C_INK,
            )
        else:
            axr.text(
                w - 0.03,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.2f}",
                va="center",
                ha="right",
                fontsize=8.2,
                weight="bold",
                color=C_RED,
            )

    fig.text(
        0.825,
        0.105,
        r"$R = 0.2 R_{\mathrm{fmt}} + 1.0 R_{\mathrm{loc}} + 1.0 R_{\mathrm{ans}} + 0.80 R_{\mathrm{consist}} - 0.08 I_{\mathrm{zoom}}$",
        ha="center",
        va="center",
        fontsize=8.8,
        color=C_INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9),
    )

    fig.savefig(OUT / "training_objective.png", dpi=240)
    plt.close(fig)


def make_core_results() -> None:
    ev = json.loads((ROOT / "results/eval_summary.json").read_text(encoding="utf-8"))
    pw = json.loads((ROOT / "results/pairwise_comparisons.json").read_text(encoding="utf-8"))

    splits = [
        ("val", "COCO\nval"),
        ("testA", "COCO\ntestA"),
        ("plus-testA", "COCO+\ntestA"),
        ("diagnostic-heldout/clean", "留出\n干净"),
        ("diagnostic-heldout/swap", "留出\n交换"),
        ("diagnostic-heldout/mirror", "留出\n镜像"),
        ("vstar", "V*\n(n=191)"),
        ("all", "全量\n(10,803)"),
    ]
    forest_labels = [
        "RefCOCO val (n=1,000)",
        "RefCOCO testA (n=1,000)",
        "RefCOCO+ testA (n=1,000)",
        "留出 干净 (n=384)",
        "留出 交换提示 (n=384)",
        "留出 镜像提示 (n=384)",
        "V* (n=191)",
        "全量汇总 (n=10,803)",
    ]
    variants = [
        ("base", "base（未微调）", C_BASE),
        ("grpo_single", "grpo_single（禁用放大）", C_SINGLE),
        ("sft", "sft（双路径 SFT）", C_SFT),
        ("grpo_active", "grpo_active（本文）", C_ACTIVE),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.4), dpi=240, gridspec_kw={"width_ratios": [1.52, 1.0]}
    )

    x = np.arange(len(splits))
    width = 0.205
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for (vk, vl, vc), off in zip(variants, offsets, strict=True):
        vals = [ev[vk]["metrics"][sk]["accuracy"] * 100.0 for sk, _ in splits]
        bars = ax1.bar(x + off, vals, width=width * 0.92, label=vl, color=vc, zorder=3)
        if vk == "grpo_active":
            for bar, val in zip(bars, vals, strict=True):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 1.4,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color=C_ACTIVE,
                    weight="bold",
                )
        elif vk == "sft":
            for bar, val in zip(bars, vals, strict=True):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    val - 2.6,
                    f"{val:.1f}",
                    ha="center",
                    va="top",
                    fontsize=6.0,
                    color="#FFFFFF",
                    weight="bold",
                    rotation=90,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lb for _, lb in splits], fontsize=8.6, color=C_INK)
    ax1.set_ylabel("准确率 (%)", fontsize=10, color=C_INK)
    ax1.set_ylim(0, 108)
    ax1.grid(axis="y", color=C_GRID, lw=0.6, alpha=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=False, fontsize=8.1)
    ax1.set_title("(a) 核心评测集准确率对比", fontsize=11.5, weight="bold", color=C_INK, pad=40)

    # Panel (b): forest plot of grpo_active - sft
    y = np.arange(len(splits))[::-1]
    means, lows, highs = [], [], []
    for sk, _ in splits:
        d = pw["grpo_active_vs_sft"][sk]["delta"]
        m = d["mean"] * 100.0
        lo, hi = d["ci"][0] * 100.0, d["ci"][1] * 100.0
        means.append(m)
        lows.append(m - lo)
        highs.append(hi - m)

    ax2.axvline(0.0, color=C_MUTED, ls="--", lw=1.1, zorder=1)
    ax2.errorbar(
        means,
        y,
        xerr=[lows, highs],
        fmt="o",
        color=C_ACTIVE,
        ecolor=C_ACTIVE,
        elinewidth=2.0,
        capsize=4,
        markersize=6.5,
        zorder=3,
    )
    for yi, m, hi in zip(y, means, highs, strict=True):
        ax2.text(
            m + hi + 0.35,
            yi,
            f"{m:+.2f} pp",
            va="center",
            ha="left",
            fontsize=8.2,
            color=C_INK,
            weight="bold" if m >= 1.0 else "normal",
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels(forest_labels, fontsize=8.3, color=C_INK)
    ax2.set_xlabel("准确率差值 grpo_active - sft（百分点, 95% CI）", fontsize=9.4, color=C_INK)
    ax2.set_xlim(-1.8, 13.8)
    ax2.grid(axis="x", color=C_GRID, lw=0.6, alpha=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) 源图分簇配对自助法增益", fontsize=11.5, weight="bold", color=C_INK, pad=40)

    fig.text(
        0.5,
        0.02,
        "注：主图聚焦核心定位、反事实抗迎合与高分辨率搜索切片；全部 12 份清单及 7 个变体（含 lang_r8 与 highres）完整数据见 results/eval_summary.json。",
        ha="center",
        fontsize=8.1,
        color=C_MUTED,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.79, bottom=0.14, wspace=0.38)
    fig.savefig(OUT / "core_results.png", dpi=240)
    plt.close(fig)


def _trailing_mean(arr: np.ndarray, window: int = 25) -> np.ndarray:
    out = np.empty_like(arr, dtype=float)
    for i in range(len(arr)):
        out[i] = arr[max(0, i - window + 1) : i + 1].mean()
    return out


def make_training_dynamics() -> None:
    act = list(read_jsonl(ROOT / "results/steps/grpo_active/steps.jsonl"))
    sng = list(read_jsonl(ROOT / "results/steps/grpo_single/steps.jsonl"))
    steps_a = np.array([r["step"] for r in act])
    steps_s = np.array([r["step"] for r in sng])
    zoom_a = np.array([r["zoom_rate"] for r in act]) * 100.0
    zoom_s = np.array([r["zoom_rate"] for r in sng]) * 100.0
    kl_a = np.array([r["kl"] for r in act])
    kl_s = np.array([r["kl"] for r in sng])

    # Non-overlapping 50-step chunk range for annotation
    chunk_means = [zoom_a[i : i + 50].mean() for i in range(0, len(zoom_a), 50)]
    lo_c, hi_c = min(chunk_means), max(chunk_means)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=240)

    ax1.axhspan(
        lo_c,
        hi_c,
        color=C_ACTIVE,
        alpha=0.09,
        zorder=0,
        label=f"50 步分块均值区间 ({lo_c:.1f}%–{hi_c:.1f}%)",
    )
    ax1.plot(steps_a, zoom_a, color=C_ACTIVE, alpha=0.16, lw=0.7, zorder=1)
    ax1.plot(
        steps_a,
        _trailing_mean(zoom_a, 25),
        color=C_ACTIVE,
        lw=2.2,
        label="grpo_active（25 步均值）",
        zorder=3,
    )
    ax1.plot(
        steps_s, zoom_s, color=C_SINGLE, lw=2.0, ls="--", label="grpo_single（恒为 0%）", zorder=3
    )
    ax1.set_title("(a) 主动放大率（未发生塌缩）", fontsize=11, weight="bold", color=C_INK, pad=10)
    ax1.set_xlabel("训练步数", fontsize=9.5, color=C_INK)
    ax1.set_ylabel("放大率 (%)", fontsize=9.5, color=C_INK)
    ax1.set_ylim(-4, 106)
    ax1.grid(axis="y", color=C_GRID, lw=0.6, alpha=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.8
    )

    ax2.plot(steps_a, kl_a, color=C_ACTIVE, alpha=0.18, lw=0.7, zorder=1)
    ax2.plot(steps_s, kl_s, color=C_SINGLE, alpha=0.16, lw=0.7, zorder=1)
    ax2.plot(
        steps_a,
        _trailing_mean(kl_a, 25),
        color=C_ACTIVE,
        lw=2.2,
        label="grpo_active（25 步均值）",
        zorder=3,
    )
    ax2.plot(
        steps_s,
        _trailing_mean(kl_s, 25),
        color=C_SINGLE,
        lw=2.0,
        ls="--",
        label="grpo_single（25 步均值）",
        zorder=3,
    )
    ax2.set_title("(b) 策略 KL 散度", fontsize=11, weight="bold", color=C_INK, pad=10)
    ax2.set_xlabel("训练步数", fontsize=9.5, color=C_INK)
    ax2.set_ylabel("KL 散度", fontsize=9.5, color=C_INK)
    ax2.grid(axis="y", color=C_GRID, lw=0.6, alpha=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.16, wspace=0.22)
    fig.savefig(OUT / "training_dynamics.png", dpi=240)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _setup_style()
    make_method_overview()
    make_training_objective()
    make_core_results()
    make_training_dynamics()
    print("Generated 4 PNG diagrams in", OUT)


if __name__ == "__main__":
    main()

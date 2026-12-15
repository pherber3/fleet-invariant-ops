#!/usr/bin/env python3
"""Generate print-native 1:1 ICML vector PDFs directly from verified JSON
results in benchmarks/results/ with crisp 8.5-9.5 pt Times New Roman labels,
zero em dashes, and zero colliding text overlays.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
FIG_DIR = PAPER_DIR / "figures"

sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "figures"))
from generate_figures import (  # noqa: E402
    C_FIXED,
    C_OURS,
    C_STOCK,
    C_TIS,
    extract_gemm_rows,
    gemm_flips,
    load_json,
    smooth,
)

C_INK = "#262626"
C_MUTED = "#484848"
C_GRID = "#eaeaea"
C_AXIS = "#cccccc"
C_CROSS = "#c92a2a"

SHAPE_LABELS = {
    "4096x4096": "4096 × 4096 (Attention Q/O)",
    "4096x14336": "4096 × 14336 (Wide N MLP)",
    "nonaligned_K4128x4096": "4128 × 4096 (Non-aligned K)",
    "narrow_4096x512": "4096 × 512 (Narrow Projection)",
    "narrow_14336x1024": "14336 × 1024 (Deep K Down-Proj.)",
    "inkling2_moe_gate_up_2304x2304": "2304 × 2304 (Inkling-2-Mini MoE Gate/Up)",
    "inkling2_moe_down_1152x2304": "1152 × 2304 (Inkling-2-Mini MoE Down)",
    "qwen35_mlp_gate_up_4096x24576": "4096 × 24576 (Qwen3.5-9B MLP Gate/Up)",
    "qwen35_mlp_down_12288x4096": "12288 × 4096 (Qwen3.5-9B MLP Down)",
}


def configure_rc() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.edgecolor": C_AXIS,
            "axes.linewidth": 0.8,
        }
    )


def format_flips_subtitle(flips: tuple[int | None, int | None, int | None]) -> str:
    cb, fx, ours = flips
    parts = []
    if cb is not None:
        parts.append(f"cuBLAS: {cb:,}")
    if fx is not None:
        parts.append(f"fixed: {fx:,}")
    if ours is not None:
        parts.append(f"ours: {ours:,}")
    return "Flips vs. B=1 (" + ", ".join(parts) + ")"


def nice_ceil(v: float) -> tuple[float, list[int]]:
    for step in [25, 50, 100, 200, 250, 400, 500]:
        if v / step <= 4.6:
            n = math.ceil(v / step)
            ymax = max(step * 3, n * step)
            ticks = list(range(0, ymax + 1, step))
            return float(ymax) * 1.07, ticks
    return v * 1.1, [0, int(v / 2), int(v)]


def spread_data_y(vals: list[tuple[float, str, str, str]], min_gap: float) -> list[tuple[float, str, str, str]]:
    items = [list(x) for x in sorted(vals, key=lambda it: it[0])]
    for _ in range(4):
        for i in range(1, len(items)):
            diff = items[i][0] - items[i - 1][0]
            if diff < min_gap:
                nudge = (min_gap - diff) / 2.0
                items[i - 1][0] = max(0.0, items[i - 1][0] - nudge)
                items[i][0] = items[i - 1][0] + min_gap
    return [(it[0], it[1], it[2], it[3]) for it in items]


def draw_gemm_ax(
    ax: plt.Axes,
    rows: list[dict[str, float]],
    title: str,
    subtitle: str,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
) -> None:
    xs = [math.log2(r["B"]) for r in rows]
    cb = [r["cublas_tf"] for r in rows]
    ours = [r["ours_tf"] for r in rows]
    tml = [r["tml_tf"] for r in rows]

    vmax = max(max(cb), max(ours), max(tml))
    ymax, yticks = nice_ceil(vmax)

    ax.fill_between(xs, tml, ours, color=C_OURS, alpha=0.09, linewidth=0, zorder=1)
    ax.plot(
        xs,
        cb,
        linestyle="--",
        color=C_STOCK,
        linewidth=1.3,
        marker="o",
        markersize=2.8,
        markerfacecolor="#ffffff",
        markeredgecolor=C_STOCK,
        markeredgewidth=0.9,
        label="cuBLAS (stock)",
        zorder=3,
    )
    ax.plot(
        xs,
        tml,
        linestyle="-",
        color=C_FIXED,
        linewidth=1.55,
        marker="o",
        markersize=2.9,
        label="Fixed tiles",
        zorder=3,
    )
    ax.plot(
        xs,
        ours,
        linestyle="-",
        color=C_OURS,
        linewidth=1.9,
        marker="o",
        markersize=3.2,
        label="Fleet-invariant (H100 = B200)",
        zorder=4,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)
    if 128 in [r["B"] for r in rows]:
        ax.axvline(math.log2(128), color=C_GRID, linestyle=":", linewidth=0.8, zorder=0)

    bs = [r["B"] for r in rows]
    xtick_bs = [b for b in [1, 4, 16, 128, 512, 4096] if b in bs]
    ax.set_xticks([math.log2(b) for b in xtick_bs])
    ax.set_xticklabels([str(b) for b in xtick_bs])
    ax.set_xlim(xs[0] - 0.25, xs[-1] + 1.55)
    ax.set_ylim(0, ymax)
    ax.set_yticks(yticks)
    ax.tick_params(axis="both", colors=C_MUTED, labelsize=8.3, length=3.0, width=0.8)

    if show_ylabel:
        ax.set_ylabel("TFLOP/s", fontsize=9.0, color=C_INK, labelpad=3)
    if show_xlabel:
        ax.set_xlabel("Batch size B", fontsize=9.0, color=C_INK, labelpad=3)

    ax.set_title(f"{title}\n", fontsize=9.5, color=C_INK, pad=2, fontweight="bold")
    ax.text(
        0.5,
        1.015,
        subtitle,
        transform=ax.transAxes,
        fontsize=8.2,
        color=C_CROSS if ("cuBLAS: 0," not in subtitle and "cuBLAS: 0)" not in subtitle) else C_MUTED,
        ha="center",
        va="bottom",
    )

    fig = ax.get_figure()
    ax_h_pt = fig.get_figheight() * 72.0 * ax.get_position().height
    min_gap_data = ymax * (9.6 / max(ax_h_pt, 30.0))

    last = rows[-1]
    end_labels = spread_data_y(
        [
            (last["cublas_tf"], f"{last['cublas_tf']:,.0f}", C_STOCK, "normal"),
            (last["ours_tf"], f"{last['ours_tf']:,.0f}", C_OURS, "bold"),
            (last["tml_tf"], f"{last['tml_tf']:,.0f}", C_FIXED, "normal"),
        ],
        min_gap=min_gap_data,
    )
    for y_pos, txt, col, weight in end_labels:
        ax.text(
            xs[-1] + 0.18,
            y_pos,
            txt,
            fontsize=8.2,
            color=col,
            fontweight=weight,
            va="center",
            ha="left",
        )


def build_gemm_figures(h100: dict[str, Any], b200: dict[str, Any]) -> None:
    h_br, b_br = h100["benchmark_report"], b200["benchmark_report"]
    all_shapes = [("mm", k) for k in h_br["mm"]] + [
        ("modern_2026_mm", k) for k in h_br["modern_2026_mm"]
    ]
    rows_by_shape: dict[str, tuple] = {}
    for suite, shape in all_shapes:
        h_rows = extract_gemm_rows(h_br, suite, shape)
        b_rows = extract_gemm_rows(b_br, suite, shape)
        h_flips = gemm_flips(h100, suite, shape)
        b_flips = gemm_flips(b200, suite, shape)
        rows_by_shape[shape] = (h_rows, b_rows, h_flips, b_flips)

        # Appendix 1x2 plot for each shape: single centered shape header, short H100 / B200 panel titles
        fig, (ax_h, ax_b) = plt.subplots(
            1, 2, figsize=(6.50, 1.92), gridspec_kw={"wspace": 0.22}
        )
        lbl = SHAPE_LABELS.get(shape, shape)
        draw_gemm_ax(ax_h, h_rows, "H100 (sm_90)", format_flips_subtitle(h_flips))
        draw_gemm_ax(
            ax_b,
            b_rows,
            "B200 (sm_100a)",
            format_flips_subtitle(b_flips),
            show_ylabel=False,
        )
        fig.suptitle(lbl, y=1.16, fontsize=9.6, fontweight="bold", color=C_INK)
        handles, labels = ax_h.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.29),
            ncol=3,
            frameon=False,
            fontsize=8.5,
            handlelength=2.0,
            columnspacing=1.5,
        )
        out_p = FIG_DIR / f"appendix_gemm_{shape}.pdf"
        fig.savefig(out_p, format="pdf", bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)

    # Main body 2x2 plot: Wide N vs Deep K with visible top-row ticks and clean inter-row divider
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(6.70, 2.54),
        gridspec_kw={"hspace": 0.82, "wspace": 0.20},
    )
    specs = [
        ("4096x14336", "Wide N (4096 × 14336)"),
        ("narrow_14336x1024", "Deep K (14336 × 1024)"),
    ]
    for r_i, (shape, desc) in enumerate(specs):
        h_rows, b_rows, h_flips, b_flips = rows_by_shape[shape]
        draw_gemm_ax(
            axes[r_i, 0],
            h_rows,
            f"H100: {desc}",
            format_flips_subtitle(h_flips),
            show_xlabel=(r_i == 1),
            show_ylabel=True,
        )
        draw_gemm_ax(
            axes[r_i, 1],
            b_rows,
            f"B200: {desc}",
            format_flips_subtitle(b_flips),
            show_xlabel=(r_i == 1),
            show_ylabel=False,
        )
    fig.add_artist(
        plt.Line2D([0.06, 0.96], [0.495, 0.495], transform=fig.transFigure, color="#e2e2e2", linewidth=0.8)
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=3,
        frameon=False,
        fontsize=8.8,
        handlelength=2.0,
        columnspacing=1.6,
    )
    out_main = FIG_DIR / "fig1_gemm_wide_vs_deep.pdf"
    fig.savefig(out_main, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Wrote {out_main.name} and 9 appendix_gemm_*.pdf")


def build_tp_figure(tp_data: dict[str, Any]) -> None:
    tp2 = tp_data["tp_results"]["2"]["allreduce_bench"]
    tp4 = tp_data["tp_results"]["4"]["allreduce_bench"]

    fig = plt.figure(figsize=(6.70, 2.18))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.34, 0.78], hspace=0.72, wspace=0.22)
    ax2 = fig.add_subplot(gs[0, 0])
    ax4 = fig.add_subplot(gs[0, 1])
    ax_strip = fig.add_subplot(gs[1, :])

    for idx, (ax, rows, title) in enumerate(
        [
            (ax2, tp2, "TP = 2 (2× H100 NVLink)"),
            (ax4, tp4, "TP = 4 (4× H100 NVLink)"),
        ]
    ):
        kbs = [r["payload_kb"] for r in rows]
        xs = [math.log2(k) for k in kbs]
        nccl = [r["nccl_f32_ms"] * 1000.0 for r in rows]
        ours = [r["oneshot_f32_ms"] * 1000.0 for r in rows]

        # Shade decode region where CUDA-IPC beats NCCL
        nccl_arr = np.array(nccl)
        ours_arr = np.array(ours)
        ax.fill_between(
            xs,
            ours_arr,
            nccl_arr,
            where=(ours_arr <= nccl_arr),
            interpolate=True,
            color=C_OURS,
            alpha=0.10,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            xs,
            nccl,
            linestyle="--",
            color=C_STOCK,
            linewidth=1.35,
            marker="o",
            markersize=2.8,
            markerfacecolor="#ffffff",
            markeredgecolor=C_STOCK,
            markeredgewidth=0.9,
            label="NCCL AllReduce",
            zorder=3,
        )
        ax.plot(
            xs,
            ours,
            linestyle="-",
            color=C_OURS,
            linewidth=1.9,
            marker="o",
            markersize=3.2,
            label="Fleet-invariant (CUDA-IPC butterfly)",
            zorder=4,
        )
        ax.set_yscale("log")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{k // 1024}M" if k >= 1024 else f"{k}K" for k in kbs])
        ax.tick_params(axis="both", colors=C_MUTED, labelsize=8.2, length=3.0, width=0.8)
        if idx == 0:
            ax.set_ylabel("Latency (µs)", fontsize=9.0, color=C_INK, labelpad=3)
        ax.set_xlabel("Payload", fontsize=8.8, color=C_INK, labelpad=2)
        ax.set_title(title, fontsize=9.5, color=C_INK, pad=4, fontweight="bold")

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=2,
        frameon=False,
        fontsize=8.8,
        handlelength=2.0,
        columnspacing=1.8,
    )

    # Bottom parity matrix strip across TP in {1, 2, 4} x 8 batch sizes = 24 cells
    ax_strip.axis("off")
    matrix = tp_data["cross_tp_x_batch_matrix"]
    batches = tp_data["batch_list"]
    stacks = [
        ("stock", "Stock cuBLAS + NCCL"),
        ("tml", "Fixed tiles + NCCL"),
        ("ours", "Fleet-invariant"),
    ]
    n_b = len(batches)
    cell_w, cell_h = 1.0, 0.78
    gap_x, gap_y, group_gap = 0.22, 0.22, 1.65
    gw = n_b * (cell_w + gap_x) - gap_x
    total_grid_w = 3 * gw + 2 * group_gap
    x_start = 0.0

    for g, tp in enumerate((1, 2, 4)):
        gx = x_start + g * (gw + group_gap)
        ax_strip.text(
            gx + gw / 2,
            3.35,
            f"TP = {tp}",
            fontsize=8.6,
            fontweight="bold",
            color=C_INK,
            ha="center",
            va="bottom",
        )
        ax_strip.text(gx, -0.25, f"B={batches[0]}", fontsize=7.8, color=C_MUTED, ha="left", va="top")
        ax_strip.text(
            gx + gw,
            -0.25,
            f"B={batches[-1]:,}",
            fontsize=7.8,
            color=C_MUTED,
            ha="right",
            va="top",
        )

    for s_idx, (key, name) in enumerate(stacks):
        ry = (2 - s_idx) * (cell_h + gap_y) + 0.15
        is_ours = key == "ours"
        ax_strip.text(
            x_start - 0.8,
            ry + cell_h / 2,
            name,
            fontsize=8.5,
            fontweight="bold" if is_ours else "normal",
            color=C_INK,
            ha="right",
            va="center",
        )
        cells = matrix[key]["cells"]
        exact = 0
        for g, tp in enumerate((1, 2, 4)):
            gx = x_start + g * (gw + group_gap)
            for b_i, b in enumerate(batches):
                ok = cells[f"TP{tp}_B{b}"]["exact_bitwise_equal"]
                exact += int(ok)
                fill = "#c7dc93" if ok else "#f5b5b2"
                rect = mpatches.FancyBboxPatch(
                    (gx + b_i * (cell_w + gap_x), ry),
                    cell_w,
                    cell_h,
                    boxstyle="round,pad=0.02,rounding_size=0.12",
                    facecolor=fill,
                    edgecolor="none",
                )
                ax_strip.add_patch(rect)
        ax_strip.text(
            x_start + total_grid_w + 0.8,
            ry + cell_h / 2,
            f"{exact}/{len(cells)} exact",
            fontsize=8.5,
            fontweight="bold" if is_ours else "normal",
            color=C_OURS if exact == len(cells) else C_CROSS,
            ha="left",
            va="center",
        )

    ax_strip.set_xlim(-11.5, total_grid_w + 8.5)
    ax_strip.set_ylim(-0.7, 3.9)

    out_tp = FIG_DIR / "fig3_tp_allreduce_butterfly.pdf"
    fig.savefig(out_tp, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Wrote {out_tp.name}")


def build_rlvr_figure(rl_data: dict[str, Any]) -> None:
    arms = rl_data["arms"]
    arm_specs = [
        ("ours_true_onpolicy", "Fleet-inv. (0%, KL = 0)", C_OURS, 1.85, 1.0, 4),
        ("stock_no_is", "Stock (26.1% diff.)", C_STOCK, 0.95, 0.85, 2),
        ("stock_tis", "Stock + TIS (23.0% diff.)", C_TIS, 0.95, 0.85, 3),
        ("tml_no_is", "Fixed tiles (17.8% diff.)", C_FIXED, 0.95, 0.85, 2),
    ]

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(3.28, 1.94),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.05], "hspace": 0.22},
    )

    for key, label, col, lw, alpha, zord in arm_specs:
        sc = arms[key]["step_curve"]
        steps = [p["step"] for p in sc]
        rews = smooth([p["mean_reward"] for p in sc], win=10)
        kls = [max(0.0, p["mean_kl_sampler_learner"]) for p in sc]

        ax_top.plot(steps, rews, label=label, color=col, linewidth=lw, alpha=alpha, zorder=zord)
        ax_bot.plot(
            steps,
            kls,
            color=col,
            linewidth=2.0 if key == "ours_true_onpolicy" else 0.75,
            alpha=1.0 if key == "ours_true_onpolicy" else 0.82,
            zorder=5 if key == "ours_true_onpolicy" else zord,
        )

    for ax in (ax_top, ax_bot):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, color=C_GRID, linewidth=0.65, zorder=0)
        ax.tick_params(axis="both", colors=C_MUTED, labelsize=8.0, length=3.0, width=0.8)

    ax_top.set_xlim(0, 300)
    ax_top.set_ylim(0.0, 1.03)
    ax_top.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_top.set_ylabel("Mean reward", fontsize=8.8, color=C_INK, labelpad=3)

    ax_bot.set_ylim(-0.00018, 0.006)
    ax_bot.set_yticks([0.0, 0.002, 0.004, 0.006])
    ax_bot.set_yticklabels(["0", "0.002", "0.004", "0.006"])
    ax_bot.set_xticks([0, 50, 100, 150, 200, 250, 300])
    ax_bot.set_ylabel("Sampler-learner KL", fontsize=8.8, color=C_INK, labelpad=3)
    ax_bot.set_xlabel("RLVR step", fontsize=8.8, color=C_INK, labelpad=3)

    ax_top.legend(
        loc="lower center",
        bbox_to_anchor=(0.46, 1.03),
        ncol=2,
        frameon=False,
        fontsize=7.6,
        handlelength=1.4,
        columnspacing=0.8,
        handletextpad=0.4,
        labelcolor=C_INK,
    )

    out_rl = FIG_DIR / "fig5_rlvr_300steps.pdf"
    fig.savefig(out_rl, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {out_rl.name}")


def replot_all() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_rc()
    h100 = load_json("h100_sm90_results.json")
    b200 = load_json("b200_sm100a_results.json")
    tp_data = load_json("h100_4gpu_tp_oneshot_results.json")
    rl_data = load_json("crossfleet_rlvr_300steps_qwen3_8b.json")

    build_gemm_figures(h100, b200)
    build_tp_figure(tp_data)
    build_rlvr_figure(rl_data)


if __name__ == "__main__":
    replot_all()

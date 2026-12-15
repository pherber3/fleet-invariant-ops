#!/usr/bin/env python3
"""Generate publication-grade SVG and interactive Plotly.js HTML figures
directly from verified JSON results in `benchmarks/results/`.

Zero external Python dependencies (standard library only).
Usage:
    python benchmarks/figures/generate_figures.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
OUT_DIR = Path(__file__).resolve().parent / "out"
SVG_DIR = OUT_DIR / "svg"
HTML_DIR = OUT_DIR / "html"

sys.path.insert(0, str(REPO_ROOT / "assets" / "fonts"))
from svg_font import FONT_STACK as FONT  # noqa: E402  (Newsreader, embedded into every SVG)
from svg_font import embed  # noqa: E402


def write_svg(path: Path, lines: list[str]) -> None:
    path.write_text(embed("\n".join(lines)), encoding="utf-8")

# Palette shared with the blog figures: olive = ours / same bits, grey dashed = stock,
# amber = fixed tiles (TML's batch-invariant kernels), plum = stock + TIS. Red stays reserved for "bits cross".
C_OURS = "#5a850c"
C_STOCK = "#6b6b6b"
C_FIXED = "#d9890b"
C_TIS = "#824665"
C_INK = "#393939"
C_MUTED = "#7a7a7a"
C_GRID = "#ececec"
C_AXIS = "#d8d8d8"
C_CROSS = "#ea3b40"  # nonzero bit flips: the bits crossed


def spread_labels(items: list[tuple[float, str]], gap: float = 15.0) -> list[tuple[float, str]]:
    """Nudge end-of-line labels apart vertically so none overlap (keeps their order)."""
    items = sorted(items, key=lambda it: it[0])
    out: list[tuple[float, str]] = []
    for y, s in items:
        if out and y - out[-1][0] < gap:
            y = out[-1][0] + gap
        out.append((y, s))
    return out


PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"


def load_json(name: str) -> dict[str, Any]:
    with open(RESULTS_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def write_plotly_html(path: Path, title: str, div_id: str, traces: list[dict], layout: dict, extra_js: str = "") -> None:
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <script src="{PLOTLY_CDN}"></script>
  <style>
    body {{ margin: 0; padding: 20px; background: #fff; font-family: {FONT}; color: {C_INK}; }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    .controls {{ margin-bottom: 12px; font-size: 14px; color: {C_MUTED}; }}
    select {{ font-family: {FONT}; font-size: 14px; padding: 4px 10px; border: 1px solid #d0d0d0; border-radius: 4px; color: {C_INK}; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div id="controls" class="controls"></div>
    <div id="{div_id}" style="width:100%;height:500px;"></div>
  </div>
  <script>
    const traces = {json.dumps(traces)};
    const layout = {json.dumps(layout)};
    Plotly.newPlot("{div_id}", traces, layout, {{responsive: true, displaylogo: false}});
    {extra_js}
  </script>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. GEMM Batch-Size Curves (Main 4096x14336 + All 9 Shapes Appendix)
# ---------------------------------------------------------------------------

SHAPE_LABELS = {
    "4096x4096": "4,096 × 4,096 (Attention Q/O)",
    "4096x14336": "4,096 × 14,336 (Llama-3-8B MLP)",
    "nonaligned_K4128x4096": "4,128 × 4,096 (Non-aligned K)",
    "narrow_4096x512": "4,096 × 512 (Narrow Proj)",
    "narrow_14336x1024": "14,336 × 1,024 (TP-Sharded MLP)",
    "inkling2_moe_gate_up_2304x2304": "2,304 × 2,304 (Inkling-2-Mini MoE Gate/Up)",
    "inkling2_moe_down_1152x2304": "1,152 × 2,304 (Inkling-2-Mini MoE Down)",
    "qwen35_mlp_gate_up_4096x24576": "4,096 × 24,576 (Qwen3.5-9B MLP Gate/Up)",
    "qwen35_mlp_down_12288x4096": "12,288 × 4,096 (Qwen3.5-9B MLP Down)",
}


def extract_gemm_rows(report: dict[str, Any], suite: str, shape: str) -> list[dict[str, float]]:
    raw = report[suite][shape]
    rows = raw["sweep"] if isinstance(raw, dict) and "sweep" in raw else raw
    out = []
    for r in rows:
        flops = 2.0 * r["B"] * r["K"] * r["N"]
        cb_tf = r.get("cublas_tflops", flops / (r["cublas_ms"] * 1e9))
        fio_tf = r.get("fio_tflops", flops / (r["fio_ms"] * 1e9))
        tml_tf = flops / (r["tml_ms"] * 1e9)
        out.append({
            "B": r["B"],
            "cublas_tf": cb_tf,
            "ours_tf": fio_tf,
            "tml_tf": tml_tf,
            "cublas_us": r["cublas_ms"] * 1000.0,
            "ours_us": r["fio_ms"] * 1000.0,
            "tml_us": r["tml_ms"] * 1000.0,
            "vs_cublas_pct": r["fio_vs_cublas_pct"],
            "vs_tml_x": r["fio_speedup_vs_tml"],
        })
    return out


def nice_ceil(v: float) -> tuple[float, list[int]]:
    if v <= 0:
        return 100.0, [0, 25, 50, 75, 100]
    for step in [25, 50, 100, 200, 250, 400, 500]:
        if v / step <= 4.6:
            n = math.ceil(v / step)
            ymax = max(step * 4, n * step)
            ticks = list(range(0, ymax + 1, step))
            return float(ymax) * 1.06, ticks
    return v * 1.1, [0, int(v / 2), int(v)]


def gemm_panel_svg(
    rows: list[dict[str, float]],
    title: str,
    subtitle: str,
    x0: float,
    y0: float,
    pw: float,
    ph: float,
) -> str:
    b_min = min(r["B"] for r in rows)
    b_max = max(r["B"] for r in rows)
    xmin, xmax = math.log2(b_min), math.log2(b_max)
    vmax = max(max(r["cublas_tf"], r["ours_tf"], r["tml_tf"]) for r in rows)
    ymax, yticks = nice_ceil(vmax)

    def sx(b: float) -> float:
        return x0 + (math.log2(b) - xmin) / max(xmax - xmin, 1.0) * pw

    def sy(v: float) -> float:
        return y0 + ph - (v / ymax) * ph

    parts = [
        f'<text x="{x0 + pw/2:.1f}" y="{y0 - 38}" font-size="18" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">{title}</text>',
        f'<text x="{x0 + pw/2:.1f}" y="{y0 - 18}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">{subtitle}</text>',
    ]
    for yt in yticks:
        yy = sy(yt)
        stroke = C_AXIS if yt == 0 else C_GRID
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 10}" y="{yy + 4.5:.1f}" font-size="12" fill="{C_MUTED}" text-anchor="end" font-family="{FONT}">{yt:,}</text>')

    parts.append(f'<text x="{x0 - 52}" y="{y0 + ph/2:.1f}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic" transform="rotate(-90 {x0-52} {y0+ph/2:.1f})">TFLOP/s</text>')

    bs = [r["B"] for r in rows]
    xtick_bs = [b for b in [1, 4, 16, 64, 128, 512, 2048, 4096] if b in bs] or bs
    for b in xtick_bs:
        xx = sx(b)
        parts.append(f'<line x1="{xx:.1f}" y1="{y0+ph}" x2="{xx:.1f}" y2="{y0+ph+5}" stroke="#b8b8b8" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y0+ph+21}" font-size="12" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}">{b}</text>')
    parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0+ph+44}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">Batch size</text>')

    if 128 in bs:
        xm = sx(128)
        parts.append(f'<line x1="{xm:.1f}" y1="{y0}" x2="{xm:.1f}" y2="{y0+ph}" stroke="{C_GRID}" stroke-width="1" stroke-dasharray="3 3"/>')

    def poly(key: str) -> str:
        return " ".join(f"{sx(r['B']):.1f},{sy(r[key]):.1f}" for r in rows)

    # Shade the throughput fixed tiles give up: the gap between ours and the fixed-tile baseline.
    band = poly("ours_tf") + " " + " ".join(f"{sx(r['B']):.1f},{sy(r['tml_tf']):.1f}" for r in reversed(rows))
    parts.append(f'<polygon points="{band}" fill="{C_OURS}" fill-opacity="0.08" stroke="none"/>')

    parts.append(f'<polyline points="{poly("cublas_tf")}" fill="none" stroke="{C_STOCK}" stroke-width="1.8" stroke-dasharray="5 4" stroke-linejoin="round"/>')
    parts.append(f'<polyline points="{poly("tml_tf")}" fill="none" stroke="{C_FIXED}" stroke-width="2.2" stroke-linejoin="round"/>')
    parts.append(f'<polyline points="{poly("ours_tf")}" fill="none" stroke="{C_OURS}" stroke-width="2.6" stroke-linejoin="round"/>')

    for r in rows:
        xx = sx(r["B"])
        parts.append(f'<circle cx="{xx:.1f}" cy="{sy(r["cublas_tf"]):.1f}" r="2.8" fill="#fff" stroke="{C_STOCK}" stroke-width="1.4"/>')
        parts.append(f'<circle cx="{xx:.1f}" cy="{sy(r["tml_tf"]):.1f}" r="3.2" fill="{C_FIXED}"/>')
        parts.append(f'<circle cx="{xx:.1f}" cy="{sy(r["ours_tf"]):.1f}" r="3.6" fill="{C_OURS}"/>')

    last = rows[-1]
    ex = sx(last["B"]) + 9
    labels = spread_labels([
        (sy(last["cublas_tf"]), f'<tspan fill="{C_STOCK}">{last["cublas_tf"]:,.0f}</tspan>'),
        (sy(last["ours_tf"]), f'<tspan fill="{C_OURS}" font-weight="bold">{last["ours_tf"]:,.0f}</tspan>'),
        (sy(last["tml_tf"]), f'<tspan fill="{C_FIXED}">{last["tml_tf"]:,.0f}</tspan>'),
    ])
    for y, s in labels:
        parts.append(f'<text x="{ex:.1f}" y="{y+4:.1f}" font-size="11.5" font-family="{FONT}">{s}</text>')
    return "\n".join(parts)


def gemm_flips(full: dict[str, Any], suite: str, shape: str) -> tuple[int | None, int | None, int | None]:
    """(cuBLAS, fixed tiles, fleet-invariant) bf16 elements that differ from the B = 1 output; None = not measured."""
    if suite == "modern_2026_mm":
        m = full["benchmark_report"]["modern_2026_mm"][shape]
        return m.get("cublas_bit_flips"), None, m.get("fio_bit_flips")
    p = full.get("parity_report", {}).get(suite, {}).get(shape)
    if not p:
        return None, None, None
    return p["stock_bit_mismatches"], p["tml_bit_mismatches"], p["fleet_invariant"]["total_bit_mismatches"]


def flips_markup(flips: tuple[int | None, int | None, int | None]) -> str:
    """Subtitle line: bit flips vs B = 1 per stack, nonzero counts in red."""
    names = ("cuBLAS", "fixed tiles", "fleet-invariant")
    bits = []
    for name, n in zip(names, flips, strict=True):
        if n is None:
            continue
        col = C_CROSS if n else C_MUTED
        bits.append(f'<tspan fill="{col}">{name} {n:,}</tspan>')
    return "bit flips: " + " · ".join(bits)


def gemm_legend(cx: float, y: float) -> str:
    entries = [
        (f'<line x1="0" y1="0" x2="26" y2="0" stroke="{C_STOCK}" stroke-width="2" stroke-dasharray="5 4"/>', "cuBLAS (stock)"),
        (f'<line x1="0" y1="0" x2="26" y2="0" stroke="{C_FIXED}" stroke-width="2.2"/><circle cx="13" cy="0" r="3.2" fill="{C_FIXED}"/>', "Fixed tiles"),
        (f'<line x1="0" y1="0" x2="26" y2="0" stroke="{C_OURS}" stroke-width="2.6"/><circle cx="13" cy="0" r="3.5" fill="{C_OURS}"/>', "Fleet-invariant (H100 = B200 bits)"),
    ]
    widths = [len(lbl) * 7.0 + 62 for _, lbl in entries]
    x = cx - sum(widths) / 2
    out = []
    for (mark, lbl), w in zip(entries, widths, strict=True):
        out.append(f'<g transform="translate({x:.1f} {y})">{mark}<text x="33" y="4.5" font-size="13.5" fill="{C_INK}" font-family="{FONT}">{lbl}</text></g>')
        x += w
    return "\n".join(out)


def render_gemm_svg(shape: str, h_rows: list[dict[str, float]], b_rows: list[dict[str, float]],
                    h_flips: tuple, b_flips: tuple, out_path: Path) -> None:
    W, H = 1100, 480
    label = SHAPE_LABELS.get(shape, shape)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
        gemm_legend(W / 2, 26),
        f'<text x="{W/2}" y="58" font-size="14" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">{label}</text>',
        '<line x1="550" y1="82" x2="550" y2="458" stroke="#ececec" stroke-width="1"/>',
        gemm_panel_svg(h_rows, "H100", flips_markup(h_flips), 82, 122, 362, 285),
        gemm_panel_svg(b_rows, "B200", flips_markup(b_flips), 632, 122, 362, 285),
        "</svg>",
    ]
    write_svg(out_path, svg)


def render_gemm_2x2(rows_by_shape: dict[str, tuple], out_path: Path) -> None:
    """Fig. 1: wide-N up-projection (stock happens to stay put) above deep-K down-projection (stock drifts)."""
    W, H = 1100, 900
    blocks = [
        ("4096x14336", "Wide N · 4,096 × 14,336"),
        ("narrow_14336x1024", "Deep K · 14,336 × 1,024"),
    ]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
        gemm_legend(W / 2, 26),
        '<line x1="550" y1="70" x2="550" y2="880" stroke="#ececec" stroke-width="1"/>',
    ]
    for i, (shape, heading) in enumerate(blocks):
        h_rows, b_rows, h_flips, b_flips = rows_by_shape[shape]
        top = 62 + i * 420
        if i:
            svg.append(f'<line x1="40" y1="{top - 6}" x2="{W-40}" y2="{top - 6}" stroke="#e5e5e5" stroke-width="1"/>')
        svg.append(f'<text x="40" y="{top + 22}" font-size="16" fill="{C_INK}" font-family="{FONT}">{heading}</text>')
        svg.append(gemm_panel_svg(h_rows, "H100", flips_markup(h_flips), 82, top + 100, 362, 240))
        svg.append(gemm_panel_svg(b_rows, "B200", flips_markup(b_flips), 632, top + 100, 362, 240))
    svg.append("</svg>")
    write_svg(out_path, svg)


def generate_all_gemm_figures(h100: dict, b200: dict) -> None:
    h_br, b_br = h100["benchmark_report"], b200["benchmark_report"]
    all_shapes: list[tuple[str, str]] = (
        [("mm", k) for k in h_br["mm"]]
        + [("modern_2026_mm", k) for k in h_br["modern_2026_mm"]]
    )

    all_data_for_html: dict[str, Any] = {}
    rows_by_shape: dict[str, tuple] = {}
    for suite, shape in all_shapes:
        h_rows = extract_gemm_rows(h_br, suite, shape)
        b_rows = extract_gemm_rows(b_br, suite, shape)
        h_flips = gemm_flips(h100, suite, shape)
        b_flips = gemm_flips(b200, suite, shape)
        all_data_for_html[shape] = {
            "label": SHAPE_LABELS.get(shape, shape),
            "h100": h_rows,
            "b200": b_rows,
        }
        rows_by_shape[shape] = (h_rows, b_rows, h_flips, b_flips)
        render_gemm_svg(shape, h_rows, b_rows, h_flips, b_flips, SVG_DIR / f"appendix_gemm_{shape}.svg")
    render_gemm_2x2(rows_by_shape, SVG_DIR / "fig1_gemm_wide_vs_deep.svg")

    # Interactive Plotly HTML with shape dropdown (defaults to 4096x14336)
    def build_traces(shape_key: str) -> list[dict]:
        entry = all_data_for_html[shape_key]
        traces = []
        for idx, (gpu, axis_sfx) in enumerate([("h100", ""), ("b200", "2")]):
            rows = entry[gpu]
            bs = [r["B"] for r in rows]
            traces.extend([
                {
                    "x": bs,
                    "y": [r["cublas_tf"] for r in rows],
                    "customdata": [[r["cublas_us"]] for r in rows],
                    "hovertemplate": "B=%{x}<br>cuBLAS: %{y:.1f} TFLOP/s (%{customdata[0]:.1f} µs)<extra></extra>",
                    "name": "cuBLAS (stock)",
                    "legendgroup": "cublas",
                    "showlegend": idx == 0,
                    "mode": "lines+markers",
                    "line": {"color": C_STOCK, "width": 2, "dash": "dash"},
                    "xaxis": f"x{axis_sfx}",
                    "yaxis": f"y{axis_sfx}",
                },
                {
                    "x": bs,
                    "y": [r["ours_tf"] for r in rows],
                    "customdata": [[r["ours_us"], r["vs_cublas_pct"], r["vs_tml_x"]] for r in rows],
                    "hovertemplate": "B=%{x}<br>Fleet-invariant: %{y:.1f} TFLOP/s (%{customdata[0]:.1f} µs)<br>%{customdata[1]:.1f}% cuBLAS · %{customdata[2]:.2f}× fixed tiles<extra></extra>",
                    "name": "Fleet-invariant (0 flips, H100 = B200)",
                    "legendgroup": "ours",
                    "showlegend": idx == 0,
                    "mode": "lines+markers",
                    "line": {"color": C_OURS, "width": 2.8},
                    "xaxis": f"x{axis_sfx}",
                    "yaxis": f"y{axis_sfx}",
                },
                {
                    "x": bs,
                    "y": [r["tml_tf"] for r in rows],
                    "customdata": [[r["tml_us"]] for r in rows],
                    "hovertemplate": "B=%{x}<br>Fixed tiles: %{y:.1f} TFLOP/s (%{customdata[0]:.1f} µs)<extra></extra>",
                    "name": "Fixed tiles (batch-invariant)",
                    "legendgroup": "fixed",
                    "showlegend": idx == 0,
                    "mode": "lines+markers",
                    "line": {"color": C_FIXED, "width": 2.2},
                    "xaxis": f"x{axis_sfx}",
                    "yaxis": f"y{axis_sfx}",
                },
            ])
        return traces

    layout = {
        "font": {"family": FONT, "color": C_INK},
        "paper_bgcolor": "#fff",
        "plot_bgcolor": "#fff",
        "legend": {"orientation": "h", "x": 0.5, "xanchor": "center", "y": 1.14},
        "grid": {"rows": 1, "columns": 2, "pattern": "independent"},
        "xaxis": {"title": "Batch size", "type": "log", "gridcolor": C_GRID},
        "yaxis": {"title": "H100 TFLOP/s", "gridcolor": C_GRID, "rangemode": "tozero"},
        "xaxis2": {"title": "Batch size", "type": "log", "gridcolor": C_GRID},
        "yaxis2": {"title": "B200 TFLOP/s", "gridcolor": C_GRID, "rangemode": "tozero"},
        "margin": {"t": 70, "b": 55, "l": 65, "r": 25},
        "annotations": [
            {"text": "<b>H100 (sm_90)</b>", "x": 0.22, "y": 1.06, "xref": "paper", "yref": "paper", "showarrow": False, "font": {"size": 15}},
            {"text": "<b>B200 (sm_100a)</b>", "x": 0.78, "y": 1.06, "xref": "paper", "yref": "paper", "showarrow": False, "font": {"size": 15}},
        ],
    }

    extra_js = f"""
    const ALL_DATA = {json.dumps(all_data_for_html)};
    const sel = document.createElement("select");
    for (const [k, v] of Object.entries(ALL_DATA)) {{
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = v.label;
      if (k === "4096x14336") opt.selected = true;
      sel.appendChild(opt);
    }}
    const ctrl = document.getElementById("controls");
    ctrl.innerHTML = "Shape: ";
    ctrl.appendChild(sel);
    sel.addEventListener("change", () => {{
      const entry = ALL_DATA[sel.value];
      const newTraces = [];
      [["h100", ""], ["b200", "2"]].forEach(([gpu, sfx], idx) => {{
        const rows = entry[gpu];
        const bs = rows.map(r => r.B);
        newTraces.push(
          {{ x: bs, y: rows.map(r => r.cublas_tf), customdata: rows.map(r => [r.cublas_us]),
             hovertemplate: "B=%{{x}}<br>cuBLAS: %{{y:.1f}} TFLOP/s (%{{customdata[0]:.1f}} µs)<extra></extra>",
             name: "cuBLAS (stock)", legendgroup: "cublas", showlegend: idx === 0, mode: "lines+markers",
             line: {{color: "{C_STOCK}", width: 2, dash: "dash"}}, xaxis: "x"+sfx, yaxis: "y"+sfx }},
          {{ x: bs, y: rows.map(r => r.ours_tf), customdata: rows.map(r => [r.ours_us, r.vs_cublas_pct, r.vs_tml_x]),
             hovertemplate: "B=%{{x}}<br>Fleet-invariant: %{{y:.1f}} TFLOP/s (%{{customdata[0]:.1f}} µs)<br>%{{customdata[1]:.1f}}% cuBLAS · %{{customdata[2]:.2f}}× fixed tiles<extra></extra>",
             name: "Fleet-invariant (0 flips, H100 = B200)", legendgroup: "ours", showlegend: idx === 0, mode: "lines+markers",
             line: {{color: "{C_OURS}", width: 2.8}}, xaxis: "x"+sfx, yaxis: "y"+sfx }},
          {{ x: bs, y: rows.map(r => r.tml_tf), customdata: rows.map(r => [r.tml_us]),
             hovertemplate: "B=%{{x}}<br>Fixed tiles: %{{y:.1f}} TFLOP/s (%{{customdata[0]:.1f}} µs)<extra></extra>",
             name: "Fixed tiles (batch-invariant)", legendgroup: "fixed", showlegend: idx === 0, mode: "lines+markers",
             line: {{color: "{C_FIXED}", width: 2.2}}, xaxis: "x"+sfx, yaxis: "y"+sfx }}
        );
      }});
      Plotly.react("gemm_plot", newTraces, layout);
    }});
    """
    write_plotly_html(HTML_DIR / "fig1_gemm_interactive.html", "GEMM Batch-Size Curves (H100 & B200)", "gemm_plot", build_traces("4096x14336"), layout, extra_js)


# ---------------------------------------------------------------------------
# 2. Fleet TP AllReduce Butterfly vs NCCL (TP=2 & TP=4 on H100)
# ---------------------------------------------------------------------------

def generate_tp_figure(tp_data: dict) -> None:
    tp2 = tp_data["tp_results"]["2"]["allreduce_bench"]
    tp4 = tp_data["tp_results"]["4"]["allreduce_bench"]

    W, H = 1100, 620

    def tp_panel(rows: list[dict], title: str, x0: float, y0: float, pw: float, ph: float) -> str:
        kbs = [r["payload_kb"] for r in rows]
        xmin, xmax = math.log2(min(kbs)), math.log2(max(kbs))
        nccl = [r["nccl_f32_ms"] * 1000.0 for r in rows]
        ours = [r["oneshot_f32_ms"] * 1000.0 for r in rows]
        # Log latency axis: equal vertical gaps mean equal speed ratios, so the small-payload
        # win (where AllReduce latency matters most for decode) is as visible as the large-payload tail.
        candidates = [10, 20, 50, 100, 200, 500, 1000, 2000]
        lo = max(t for t in candidates if t <= 0.8 * min(nccl + ours))
        hi = min(t for t in candidates if t >= max(nccl + ours))
        yticks = [t for t in candidates if lo <= t <= hi]
        lmin, lmax = math.log10(lo), math.log10(hi)

        def sx(kb: float) -> float:
            return x0 + (math.log2(kb) - xmin) / max(xmax - xmin, 1.0) * pw

        def sy(us: float) -> float:
            return y0 + ph - (math.log10(us) - lmin) / (lmax - lmin) * ph

        parts = [
            f'<text x="{x0+pw/2:.1f}" y="{y0-34}" font-size="18" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">{title}</text>',
        ]
        # Crossover where NCCL overtakes the butterfly; the olive win band below stops there.
        cross = next((i for i in range(1, len(rows)) if ours[i] > nccl[i]), None)
        if cross is not None:
            r0 = nccl[cross - 1] / ours[cross - 1]
            r1 = nccl[cross] / ours[cross]
            f = (r0 - 1.0) / (r0 - r1)
            xc = sx(kbs[cross - 1]) + f * (sx(kbs[cross]) - sx(kbs[cross - 1]))
        for yt in yticks:
            yy = sy(yt)
            parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_AXIS if yt==lo else C_GRID}" stroke-width="1"/>')
            parts.append(f'<text x="{x0-10}" y="{yy+4.5:.1f}" font-size="12" fill="{C_MUTED}" text-anchor="end" font-family="{FONT}">{yt:,}</text>')
        parts.append(f'<text x="{x0-48}" y="{y0+ph/2:.1f}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic" transform="rotate(-90 {x0-48} {y0+ph/2:.1f})">Latency (µs)</text>')

        for kb in kbs:
            xx = sx(kb)
            lbl = f"{kb//1024} MB" if kb >= 1024 else f"{kb} KB"
            parts.append(f'<line x1="{xx:.1f}" y1="{y0+ph}" x2="{xx:.1f}" y2="{y0+ph+5}" stroke="#b8b8b8" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{y0+ph+21}" font-size="11.5" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}">{lbl}</text>')
        parts.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+44}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">Payload</text>')

        # Olive band only where the butterfly is ahead, closed at the interpolated crossover.
        n_win = cross if cross is not None else len(rows)
        top = [(sx(k), sy(v)) for k, v in zip(kbs[:n_win], nccl[:n_win], strict=True)]
        bot = [(sx(k), sy(v)) for k, v in zip(kbs[:n_win], ours[:n_win], strict=True)]
        if cross is not None:
            yc = sy(nccl[cross - 1]) + f * (sy(nccl[cross]) - sy(nccl[cross - 1]))
            top.append((xc, yc))
        band = " ".join(f"{x:.1f},{y:.1f}" for x, y in top + bot[::-1])
        parts.append(f'<polygon points="{band}" fill="{C_OURS}" fill-opacity="0.08" stroke="none"/>')
        p_nccl = " ".join(f"{sx(k):.1f},{sy(v):.1f}" for k, v in zip(kbs, nccl, strict=True))
        p_ours = " ".join(f"{sx(k):.1f},{sy(v):.1f}" for k, v in zip(kbs, ours, strict=True))
        parts.append(f'<polyline points="{p_nccl}" fill="none" stroke="{C_STOCK}" stroke-width="1.8" stroke-dasharray="5 4" stroke-linejoin="round"/>')
        parts.append(f'<polyline points="{p_ours}" fill="none" stroke="{C_OURS}" stroke-width="2.6" stroke-linejoin="round"/>')
        for k, vn, vo in zip(kbs, nccl, ours, strict=True):
            xx = sx(k)
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(vn):.1f}" r="2.8" fill="#fff" stroke="{C_STOCK}" stroke-width="1.4"/>')
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(vo):.1f}" r="3.6" fill="{C_OURS}"/>')
        return "\n".join(parts)

    def parity_strip(y0: float) -> str:
        """3 stacks x (TP x batch) cells: did row-0 log-softmax match TP = 1, B = 1 bit for bit?"""
        matrix = tp_data["cross_tp_x_batch_matrix"]
        batches = tp_data["batch_list"]
        stacks = [("stock", "Stock cuBLAS + NCCL"), ("tml", "Fixed tiles + NCCL"), ("ours", "Fleet-invariant")]
        cs, gap, ggap = 15, 3, 26
        gw = len(batches) * (cs + gap) - gap
        label_w, score_w = 170, 110
        total_w = label_w + 3 * gw + 2 * ggap + score_w
        x_cells = (W - total_w) / 2 + label_w
        parts = [
            f'<line x1="40" y1="{y0-14}" x2="{W-40}" y2="{y0-14}" stroke="#e5e5e5" stroke-width="1"/>',
            f'<text x="{W/2}" y="{y0+12}" font-size="15" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">Bitwise match vs TP = 1, B = 1</text>',
        ]
        gy = y0 + 42
        for g, tp in enumerate((1, 2, 4)):
            gx = x_cells + g * (gw + ggap)
            parts.append(f'<text x="{gx + gw/2:.1f}" y="{gy}" font-size="12.5" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">TP = {tp}</text>')
            parts.append(f'<text x="{gx:.1f}" y="{gy + 3*(cs+gap) + 28:.1f}" font-size="10.5" fill="{C_MUTED}" font-family="{FONT}">B = {batches[0]}</text>')
            parts.append(f'<text x="{gx + gw:.1f}" y="{gy + 3*(cs+gap) + 28:.1f}" font-size="10.5" fill="{C_MUTED}" text-anchor="end" font-family="{FONT}">{batches[-1]:,}</text>')
        for s, (key, name) in enumerate(stacks):
            cells = matrix[key]["cells"]
            ry = gy + 10 + s * (cs + gap)
            weight = ' font-weight="bold"' if key == "ours" else ""
            parts.append(f'<text x="{x_cells - 12:.1f}" y="{ry + cs - 3:.1f}" font-size="12.5" fill="{C_INK}" text-anchor="end" font-family="{FONT}"{weight}>{name}</text>')
            exact = 0
            for g, tp in enumerate((1, 2, 4)):
                gx = x_cells + g * (gw + ggap)
                for b_i, b in enumerate(batches):
                    ok = cells[f"TP{tp}_B{b}"]["exact_bitwise_equal"]
                    exact += ok
                    fill = "#cfe0a0" if ok else "#f7b8b4"
                    parts.append(f'<rect x="{gx + b_i*(cs+gap):.1f}" y="{ry:.1f}" width="{cs}" height="{cs}" rx="2" fill="{fill}"/>')
            col = C_OURS if exact == len(cells) else C_CROSS
            parts.append(f'<text x="{x_cells + 3*gw + 2*ggap + 14:.1f}" y="{ry + cs - 3:.1f}" font-size="12.5" fill="{col}" font-family="{FONT}"{weight}>{exact} / {len(cells)} exact</text>')
        return "\n".join(parts)

    ly = 24
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
        f'<line x1="300" y1="{ly}" x2="326" y2="{ly}" stroke="{C_STOCK}" stroke-width="2" stroke-dasharray="5 4"/>',
        f'<text x="333" y="{ly+4.5}" font-size="13.5" fill="{C_INK}" font-family="{FONT}">NCCL AllReduce</text>',
        f'<line x1="500" y1="{ly}" x2="526" y2="{ly}" stroke="{C_OURS}" stroke-width="2.6"/>',
        f'<circle cx="513" cy="{ly}" r="3.5" fill="{C_OURS}"/>',
        f'<text x="533" y="{ly+4.5}" font-size="13.5" fill="{C_INK}" font-family="{FONT}">Fleet-invariant (CUDA-IPC butterfly)</text>',
        '<line x1="550" y1="58" x2="550" y2="420" stroke="#ececec" stroke-width="1"/>',
        tp_panel(tp2, "TP = 2 (2× H100 NVLink)", 82, 96, 415, 275),
        tp_panel(tp4, "TP = 4 (4× H100 NVLink)", 632, 96, 415, 275),
        parity_strip(452),
        "</svg>",
    ]
    write_svg(SVG_DIR / "fig3_tp_allreduce_butterfly.svg", svg)

    # Plotly HTML
    traces = []
    for idx, (rows, sfx) in enumerate([(tp2, ""), (tp4, "2")]):
        kbs = [r["payload_kb"] for r in rows]
        traces.extend([
            {
                "x": kbs, "y": [r["nccl_f32_ms"] * 1000 for r in rows],
                "name": "NCCL AllReduce", "legendgroup": "nccl", "showlegend": idx == 0,
                "mode": "lines+markers", "line": {"color": C_STOCK, "width": 2, "dash": "dash"},
                "xaxis": f"x{sfx}", "yaxis": f"y{sfx}",
            },
            {
                "x": kbs, "y": [r["oneshot_f32_ms"] * 1000 for r in rows],
                "name": "Fleet-invariant (CUDA-IPC butterfly)", "legendgroup": "ours", "showlegend": idx == 0,
                "mode": "lines+markers", "line": {"color": C_OURS, "width": 2.6},
                "xaxis": f"x{sfx}", "yaxis": f"y{sfx}",
            },
        ])
    layout = {
        "font": {"family": FONT, "color": C_INK},
        "paper_bgcolor": "#fff", "plot_bgcolor": "#fff",
        "legend": {"orientation": "h", "x": 0.5, "xanchor": "center", "y": 1.14},
        "grid": {"rows": 1, "columns": 2, "pattern": "independent"},
        "xaxis": {"title": "Payload (KB, log)", "type": "log", "gridcolor": C_GRID},
        "yaxis": {"title": "TP=2 Latency (µs)", "type": "log", "gridcolor": C_GRID},
        "xaxis2": {"title": "Payload (KB, log)", "type": "log", "gridcolor": C_GRID},
        "yaxis2": {"title": "TP=4 Latency (µs)", "type": "log", "gridcolor": C_GRID},
        "margin": {"t": 70, "b": 55, "l": 65, "r": 25},
    }
    write_plotly_html(HTML_DIR / "fig3_tp_allreduce_butterfly.html", "TP AllReduce: CUDA-IPC Butterfly vs NCCL", "tp_plot", traces, layout)


# ---------------------------------------------------------------------------
# 2b. 5D Parallelism & 2x2 Multi-Node Parity + Latency (Twin of TP Figure)
# ---------------------------------------------------------------------------

def generate_5d_multinode_figure(d5: dict) -> None:
    """Bitwise match vs 1 GPU for each parallelism axis, on 1x2, 1x4 (one node) and 2x2 (two nodes)."""
    intra = d5["intra_node_4xh100_5d"]
    mn = d5["multinode_2nodes_x_2h100"]

    def pp_max(pp: int, key: str) -> int:
        return max(r[key] for r in intra["pp"] if r["pp"] == pp)

    def by(axis: str, field: str, n: int) -> dict:
        return next(r for r in intra[axis] if r[field] == n)

    dp = {r["dp_fsdp"]: r for r in intra["dp"]["fsdp_sweep"]}
    # (stock flips, fleet-invariant flips) per topology.
    axes = [
        ("DP", [(dp[2]["stock_flips_vs_dp1"], dp[2]["ours_flips_vs_dp1"]),
                (dp[4]["stock_flips_vs_dp1"], dp[4]["ours_flips_vs_dp1"]),
                (mn["multinode_dp"]["stock_flips_vs_dp1"], mn["multinode_dp"]["ours_flips_vs_dp1"])]),
        ("PP", [(pp_max(2, "stock_flips_vs_pp1_mb128"), pp_max(2, "ours_flips_vs_pp1_mb128")),
                (pp_max(4, "stock_flips_vs_pp1_mb128"), pp_max(4, "ours_flips_vs_pp1_mb128")),
                (mn["multinode_pp"]["stock_flips_vs_pp1"], mn["multinode_pp"]["ours_flips_vs_pp1"])]),
        ("CP", [(by("cp", "cp", n)["stock_ring_flips_vs_cp1"], by("cp", "cp", n)["ours_page_lse_flips_vs_cp1"]) for n in (2, 4)]
               + [(mn["multinode_cp"]["stock_ring_flips_vs_cp1"], mn["multinode_cp"]["ours_page_lse_flips_vs_cp1"])]),
        ("TP", [(by("tp", "tp", n)["stock_nccl_flips_vs_tp1"], by("tp", "tp", n)["ours_bfly_flips_vs_tp1"]) for n in (2, 4)]
               + [(mn["multinode_tp_hierarchical_bfly"]["stock_nccl_flips_vs_1gpu"], mn["multinode_tp_hierarchical_bfly"]["ours_hier_flips_vs_1gpu"])]),
        ("EP", [(by("ep", "ep", n)["stock_deepep_style_flips_vs_ep1"], by("ep", "ep", n)["ours_canonical_slot_flips_vs_ep1"]) for n in (2, 4)]
               + [(mn["multinode_ep"]["stock_deepep_flips_vs_ep1"], mn["multinode_ep"]["ours_canonical_flips_vs_ep1"])]),
    ]
    topos = ("1×2", "1×4", "2×2")
    stacks = [(0, "Stock"), (1, "Fleet-invariant")]

    W, H = 760, 172
    cs, gap, ggap = 26, 4, 30
    gw = len(topos) * (cs + gap) - gap
    label_w, score_w = 130, 120
    total_w = label_w + len(axes) * gw + (len(axes) - 1) * ggap + score_w
    x_cells = (W - total_w) / 2 + label_w
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
        f'<text x="{W/2}" y="30" font-size="15" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">Bitwise match vs 1 GPU</text>',
    ]
    hy = 70
    for a, (axis, _) in enumerate(axes):
        gx = x_cells + a * (gw + ggap)
        svg.append(f'<text x="{gx + gw/2:.1f}" y="{hy}" font-size="13" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">{axis}</text>')
        for t, topo in enumerate(topos):
            svg.append(f'<text x="{gx + t*(cs+gap) + cs/2:.1f}" y="{hy + 18}" font-size="10.5" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}">{topo}</text>')
    for s, name in stacks:
        ry = hy + 30 + s * (cs + gap)
        weight = ' font-weight="bold"' if s else ""
        svg.append(f'<text x="{x_cells - 12:.1f}" y="{ry + cs/2 + 4.5:.1f}" font-size="12.5" fill="{C_INK}" text-anchor="end" font-family="{FONT}"{weight}>{name}</text>')
        exact = total = 0
        for a, (_, cells) in enumerate(axes):
            gx = x_cells + a * (gw + ggap)
            for t, pair in enumerate(cells):
                flips = pair[s]
                total += 1
                exact += flips == 0
                fill = "#cfe0a0" if flips == 0 else "#f7b8b4"
                svg.append(f'<rect x="{gx + t * (cs + gap):.1f}" y="{ry:.1f}" width="{cs}" height="{cs}" rx="2" fill="{fill}"/>')
        col = C_OURS if exact == total else C_CROSS
        sx_end = x_cells + len(axes) * gw + (len(axes) - 1) * ggap + 14
        svg.append(f'<text x="{sx_end:.1f}" y="{ry + cs/2 + 4.5:.1f}" font-size="12.5" fill="{col}" font-family="{FONT}"{weight}>{exact} / {total} exact</text>')
    svg.append("</svg>")
    write_svg(SVG_DIR / "fig3b_5d_multinode.svg", svg)

def generate_models_parity_figure(serving: dict, modern: dict) -> None:
    """Exact-match grid for three architectures: batch stability per chip and H100 == B200."""
    stacks = (("stock", "Stock"), ("tml", "Fixed tiles"), ("ours", "Fleet-invariant"))
    cross_m = modern["cross_chip_h100_vs_b200_parity"]
    cross_s = serving["cross_chip_h100_vs_b200_parity"]
    hyb = modern["b200"]["qwen3_5_9b"]["hybrid_rl_h100_decode_to_b200_prefill"]

    def serve_ok(chip: str, st: str) -> bool:
        s = serving[f"serving_{chip}"]["serving"][st]
        return s["probe_token_seq_mismatches_vs_solo"] == 0 and s["probe_step0_logprob_mismatches_vs_solo"] == 0

    def batch_ok(chip: str, model: str, st: str) -> bool:
        s = modern[chip][model]["stacks"][st]
        decode = s.get("total_decode_24tok_batch_flips", s.get("total_decode_32tok_batch_flips"))
        return s["total_batch_bf16_flips"] == 0 and decode == 0

    rl8 = serving["crossfleet_rl_h100_tp2_to_b200_tp1"]
    rl_ink = modern["b200"]["inkling_2_mini"].get("rl_h100_decode_to_b200_prefill")
    # (model, [(column label, {stack: exact? | None = not measured})])
    groups = [
        ("Qwen3-8B · vLLM", [
            ("H100", {st: serve_ok("h100", st) for st, _ in stacks}),
            ("B200", {st: serve_ok("b200", st) for st, _ in stacks}),
            ("H100 = B200", {st: cross_s[st]["h100_eq_b200_completion_tokens"]
                             and cross_s[st]["h100_eq_b200_step0_logprob_sha256"] for st, _ in stacks}),
            ("decode =|prefill", {st: rl8[st]["chosen_token_fp32_bit_flips"] == 0 for st, _ in stacks}),
        ]),
        ("Inkling-2-Mini", [
            ("H100", {st: batch_ok("h100", "inkling_2_mini", st) for st, _ in stacks}),
            ("B200", {st: batch_ok("b200", "inkling_2_mini", st) for st, _ in stacks}),
            ("H100 = B200", {st: cross_m["inkling_2_mini_decode_24tok_sha256_match"][st]
                             and cross_m["inkling_2_mini_solo_lp32_sha256_match"][st] for st, _ in stacks}),
            ("decode =|prefill", {st: (rl_ink[st]["chosen_token_fp32_bit_flips"] == 0) if rl_ink else None
                                  for st, _ in stacks}),
        ]),
        ("Qwen3.5-9B", [
            ("H100", {st: batch_ok("h100", "qwen3_5_9b", st) for st, _ in stacks}),
            ("B200", {st: batch_ok("b200", "qwen3_5_9b", st) for st, _ in stacks}),
            ("H100 = B200", {st: cross_m["qwen3_5_9b_decode_32tok_sha256_match"][st]
                             and cross_m["qwen3_5_9b_solo_lp32_sha256_match"][st] for st, _ in stacks}),
            ("decode =|prefill", {st: hyb[st]["chosen_token_fp32_bit_flips"] == 0 for st, _ in stacks}),
        ]),
    ]

    W, H = 1060, 246
    cs, gap, ggap = 28, 6, 64
    col_w = 66
    label_w, score_w = 130, 110
    gws = [len(cols) * col_w - (col_w - cs) for _, cols in groups]
    total_w = label_w + sum(gws) + (len(groups) - 1) * ggap + score_w
    x_cells = (W - total_w) / 2 + label_w
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
        f'<text x="{W/2}" y="30" font-size="15" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">Bitwise match, three architectures</text>',
    ]
    hy, ty = 58, 106
    gx = x_cells
    starts = []
    for (model, cols), gw in zip(groups, gws, strict=True):
        starts.append(gx)
        svg.append(f'<text x="{gx + gw/2:.1f}" y="{hy}" font-size="13" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">{model}</text>')
        svg.append(f'<line x1="{gx:.1f}" y1="{hy + 7}" x2="{gx + gw:.1f}" y2="{hy + 7}" stroke="#d8d8d8" stroke-width="1"/>')
        for c, (lab, _) in enumerate(cols):
            lines = lab.split("|")
            for i, line in enumerate(lines):
                yl = ty - 13 * (len(lines) - 1 - i)
                svg.append(f'<text x="{gx + c*col_w + cs/2:.1f}" y="{yl}" font-size="10.5" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}">{line}</text>')
        gx += gw + ggap
    for s, (st, name) in enumerate(stacks):
        ry = ty + 14 + s * (cs + gap)
        weight = ' font-weight="bold"' if st == "ours" else ""
        svg.append(f'<text x="{x_cells - 12:.1f}" y="{ry + cs/2 + 4.5:.1f}" font-size="12.5" fill="{C_INK}" text-anchor="end" font-family="{FONT}"{weight}>{name}</text>')
        exact = total = 0
        for (_, cols), x0 in zip(groups, starts, strict=True):
            for c, (_, res) in enumerate(cols):
                x = x0 + c * col_w
                if res[st] is None:
                    svg.append(f'<rect x="{x + 0.5:.1f}" y="{ry + 0.5:.1f}" width="{cs - 1}" height="{cs - 1}" rx="2" fill="none" stroke="{C_AXIS}" stroke-dasharray="2 2"/>')
                    continue
                ok = bool(res[st])
                total += 1
                exact += ok
                svg.append(f'<rect x="{x:.1f}" y="{ry:.1f}" width="{cs}" height="{cs}" rx="2" fill="{"#cfe0a0" if ok else "#f7b8b4"}"/>')
        col = C_OURS if exact == total else C_CROSS
        svg.append(f'<text x="{starts[-1] + gws[-1] + 16:.1f}" y="{ry + cs/2 + 4.5:.1f}" font-size="12.5" fill="{col}" font-family="{FONT}"{weight}>{exact} / {total} exact</text>')
    svg.append("</svg>")
    write_svg(SVG_DIR / "fig6_models_parity.svg", svg)



# ---------------------------------------------------------------------------
# 3. 300-Step Cross-Fleet RLVR (Stacked TML Fig. 16 Style: Mean Reward + KL)
# ---------------------------------------------------------------------------

def smooth(vals: list[float], win: int = 5) -> list[float]:
    out = []
    for i in range(len(vals)):
        lo = max(0, i - win + 1)
        out.append(sum(vals[lo : i + 1]) / (i - lo + 1))
    return out


def generate_rlvr_figure(rl_data: dict) -> None:
    arms = rl_data["arms"]
    def arm_label(key: str, name: str) -> str:
        a = arms[key]
        flips, toks = a["total_chosen_token_bit_flips_across_300_steps"], a["total_rollout_tokens_across_300_steps"]
        share = "0 flipped" if flips == 0 else f"{100.0 * flips / toks:.1f}% flipped"
        return f"{name} · {share}"

    arm_meta = [
        ("ours_true_onpolicy", arm_label("ours_true_onpolicy", "Fleet-invariant, true on-policy"), C_OURS, "2.6", ""),
        ("stock_no_is", arm_label("stock_no_is", "Stock cuBLAS + NCCL"), C_STOCK, "1.4", ""),
        ("stock_tis", arm_label("stock_tis", "Stock + truncated IS"), C_TIS, "1.4", ""),
        ("tml_no_is", arm_label("tml_no_is", "Fixed tiles + NCCL"), C_FIXED, "1.4", ""),
    ]
    reward_win = 10

    W, H = 960, 590
    x0, pw = 95, 825
    top_y0, top_h = 84, 190
    bot_y0, bot_h = 322, 190

    def sx(step: float) -> float:
        return x0 + step / 299.0 * pw

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
    ]
    # Legend as a 2 x 2 block: each arm with its share of flipped chosen tokens and its wall-clock.
    for i, (key, label, col, _sw, _) in enumerate(arm_meta):
        lx = x0 + 40 + (i % 2) * (pw / 2)
        ly = 22 + (i // 2) * 22
        svg.append(f'<line x1="{lx:.1f}" y1="{ly}" x2="{lx+24:.1f}" y2="{ly}" stroke="{col}" stroke-width="{2.6 if key == "ours_true_onpolicy" else 2}"/>')
        weight = ' font-weight="bold"' if key == "ours_true_onpolicy" else ""
        svg.append(f'<text x="{lx+31:.1f}" y="{ly+4.5}" font-size="13" fill="{C_INK}" font-family="{FONT}"{weight}>{label}</text>')

    # Shared vertical gridlines
    for xt in [0, 50, 100, 150, 200, 250, 300]:
        xx = x0 + (xt / 300.0) * pw
        svg.append(f'<line x1="{xx:.1f}" y1="{top_y0}" x2="{xx:.1f}" y2="{top_y0+top_h}" stroke="{C_GRID}" stroke-width="1"/>')
        svg.append(f'<line x1="{xx:.1f}" y1="{bot_y0}" x2="{xx:.1f}" y2="{bot_y0+bot_h}" stroke="{C_GRID}" stroke-width="1"/>')

    # --- Top panel: mean reward, moving average for readability ---
    for yt in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = top_y0 + top_h - yt * top_h
        svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_AXIS if yt==0 else C_GRID}" stroke-width="1"/>')
        svg.append(f'<text x="{x0-10}" y="{yy+4:.1f}" font-size="12" fill="{C_MUTED}" text-anchor="end" font-family="{FONT}">{yt:.1f}</text>')
    svg.append(f'<text x="40" y="{top_y0+top_h/2:.1f}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic" transform="rotate(-90 40 {top_y0+top_h/2:.1f})">Mean reward</text>')
    for key, _, col, sw, _dash in reversed(arm_meta):
        sc = arms[key]["step_curve"]
        rews = smooth([p["mean_reward"] for p in sc], win=reward_win)
        pts = " ".join(f"{sx(p['step']):.1f},{top_y0 + top_h - r*top_h:.1f}" for p, r in zip(sc, rews, strict=True))
        op = "1" if key == "ours_true_onpolicy" else "0.8"
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-opacity="{op}" stroke-linejoin="round"/>')

    # --- Bottom panel: sampler-learner KL, linear 0 to 0.006 like TML Fig. 16 ---
    kl_max = 0.006
    for yt in [0.0, 0.002, 0.004, 0.006]:
        yy = bot_y0 + bot_h - (yt / kl_max) * bot_h
        lbl = "0" if yt == 0 else f"{yt:.3f}"
        svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_AXIS if yt==0 else C_GRID}" stroke-width="1"/>')
        svg.append(f'<text x="{x0-10}" y="{yy+4:.1f}" font-size="12" fill="{C_MUTED}" text-anchor="end" font-family="{FONT}">{lbl}</text>')
    svg.append(f'<text x="40" y="{bot_y0+bot_h/2:.1f}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic" transform="rotate(-90 40 {bot_y0+bot_h/2:.1f})">Sampler–learner KL</text>')
    for xt in [0, 50, 100, 150, 200, 250, 300]:
        xx = x0 + (xt / 300.0) * pw
        svg.append(f'<line x1="{xx:.1f}" y1="{bot_y0+bot_h}" x2="{xx:.1f}" y2="{bot_y0+bot_h+5}" stroke="#b8b8b8" stroke-width="1"/>')
        svg.append(f'<text x="{xx:.1f}" y="{bot_y0+bot_h+21}" font-size="12" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}">{xt}</text>')
    svg.append(f'<text x="{x0+pw/2:.1f}" y="{bot_y0+bot_h+44}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">Step</text>')

    # Spikes above the axis run off the top edge (clipped by the frame, not flattened onto it);
    # each run of consecutive off-scale steps gets one caret at the top edge.
    svg.append(f'<clipPath id="klclip"><rect x="{x0}" y="{bot_y0}" width="{pw}" height="{bot_h + 2}"/></clipPath>')
    clipped = False
    for key, _, col, sw, _dash in reversed(arm_meta):
        sc = arms[key]["step_curve"]
        pts = " ".join(
            f"{sx(p['step']):.1f},{bot_y0 + bot_h - max(0.0, p['mean_kl_sampler_learner'])/kl_max*bot_h:.1f}"
            for p in sc
        )
        op = "1" if key == "ours_true_onpolicy" else "0.75"
        width = sw if key == "ours_true_onpolicy" else "1.1"
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{width}" stroke-opacity="{op}" stroke-linejoin="round" clip-path="url(#klclip)"/>')
        runs: list[list[int]] = []
        for p in sc:
            if p["mean_kl_sampler_learner"] > kl_max:
                if runs and p["step"] == runs[-1][-1] + 1:
                    runs[-1].append(p["step"])
                else:
                    runs.append([p["step"]])
        for run in runs:
            clipped = True
            xx = (sx(run[0]) + sx(run[-1])) / 2
            svg.append(f'<path d="M{xx-3.5:.1f} {bot_y0-1:.1f} L{xx:.1f} {bot_y0-7:.1f} L{xx+3.5:.1f} {bot_y0-1:.1f} z" fill="{col}"/>')
    if clipped:
        svg.append(f'<text x="{x0+pw:.1f}" y="{bot_y0-10:.1f}" font-size="11.5" fill="{C_MUTED}" text-anchor="end" font-style="italic" font-family="{FONT}">▴ clipped</text>')
    svg.append(f'<text x="{x0:.1f}" y="{bot_y0-10:.1f}" font-size="12.5" fill="{C_OURS}" font-style="italic" font-family="{FONT}">Fleet-invariant: KL = 0</text>')

    svg.append("</svg>")
    write_svg(SVG_DIR / "fig5_rlvr_300steps.svg", svg)

    # Plotly HTML (stacked 2-row layout matching TML Fig. 16)
    traces = []
    for key, label, col, _, _ in arm_meta:
        sc = arms[key]["step_curve"]
        steps = [p["step"] for p in sc]
        rews = smooth([p["mean_reward"] for p in sc], win=reward_win)
        kls = [max(0.0, p["mean_kl_sampler_learner"]) for p in sc]
        traces.append({
            "x": steps, "y": rews,
            "name": label, "legendgroup": key, "showlegend": True,
            "mode": "lines", "line": {"color": col, "width": 2.4 if key == "ours_true_onpolicy" else 1.7},
            "xaxis": "x", "yaxis": "y",
        })
        traces.append({
            "x": steps, "y": kls,
            "name": label, "legendgroup": key, "showlegend": False,
            "mode": "lines", "line": {"color": col, "width": 2.4 if key == "ours_true_onpolicy" else 1.7},
            "xaxis": "x2", "yaxis": "y2",
        })
    layout = {
        "font": {"family": FONT, "color": C_INK},
        "paper_bgcolor": "#fff", "plot_bgcolor": "#fff",
        "legend": {"x": 0.02, "y": 0.44, "bgcolor": "rgba(255,255,255,0.85)"},
        "grid": {"rows": 2, "columns": 1, "pattern": "independent", "roworder": "top to bottom"},
        "xaxis": {"matches": "x2", "showticklabels": False, "gridcolor": C_GRID},
        "yaxis": {"title": "Mean reward", "gridcolor": C_GRID, "range": [0, 1.02]},
        "xaxis2": {"title": "Step", "gridcolor": C_GRID},
        "yaxis2": {"title": "KL-Divergence", "gridcolor": C_GRID, "range": [-0.0003, 0.0065]},
        "margin": {"t": 40, "b": 55, "l": 75, "r": 25},
    }
    write_plotly_html(HTML_DIR / "fig5_rlvr_300steps.html", "300-Step Cross-Fleet RLVR", "rlvr_plot", traces, layout)


def main() -> None:
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    HTML_DIR.mkdir(parents=True, exist_ok=True)

    h100 = load_json("h100_sm90_results.json")
    b200 = load_json("b200_sm100a_results.json")
    tp_data = load_json("h100_4gpu_tp_oneshot_results.json")
    d5_data = load_json("parallelism_5d_and_multinode_rdma_results.json")
    rl_data = load_json("crossfleet_rlvr_300steps_qwen3_8b.json")
    serving_data = load_json("qwen3_8b_serving_and_rl_results.json")
    modern_data = load_json("modern_2026_inkling_qwen35_results.json")

    generate_all_gemm_figures(h100, b200)
    generate_tp_figure(tp_data)
    generate_5d_multinode_figure(d5_data)
    generate_models_parity_figure(serving_data, modern_data)
    generate_rlvr_figure(rl_data)

    svgs = sorted(SVG_DIR.glob("*.svg"))
    htmls = sorted(HTML_DIR.glob("*.html"))
    print(f"Generated {len(svgs)} SVGs in {SVG_DIR}")
    for p in svgs:
        print("  SVG:", p.name)
    print(f"Generated {len(htmls)} interactive HTMLs in {HTML_DIR}")
    for p in htmls:
        print("  HTML:", p.name)


if __name__ == "__main__":
    main()

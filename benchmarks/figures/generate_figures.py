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
ASSETS_DIR = REPO_ROOT / "assets"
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


# ---------------------------------------------------------------------------
# 4. Part 2 Visual Suite (Stock Non-Det vs. Naive KL = 0 vs. Ours)
# ---------------------------------------------------------------------------

def write_dual_svg(svg_name: str, asset_name: str, lines: list[str]) -> None:
    """Write embedded-Newsreader SVG to both `benchmarks/figures/out/svg/` and `assets/`."""
    rendered = embed("\n".join(lines))
    (SVG_DIR / svg_name).write_text(rendered, encoding="utf-8")
    (ASSETS_DIR / asset_name).write_text(rendered, encoding="utf-8")


def legend_2x2_svg(x0: float, pw: float, y0: float, entries: list[tuple[str, str, bool]]) -> str:
    """Two-row centered legend block matching the v1 RLVR / GEMM visual style."""
    out = []
    col_w = pw / 2.0
    for i, (mark, label, bold) in enumerate(entries):
        lx = x0 + (i % 2) * col_w
        ly = y0 + (i // 2) * 22
        weight = ' font-weight="bold"' if bold else ""
        out.append(
            f'<g transform="translate({lx:.1f} {ly:.1f})">{mark}'
            f'<text x="32" y="4.5" font-size="13" fill="{C_INK}" font-family="{FONT}"{weight}>{label}</text></g>'
        )
    return "\n".join(out)


def generate_part2_strahler_tp_figure(strahler: dict, tbik_cmp: dict) -> None:
    """2x2 H100 | B200 throughput curves across batch sizes for 16-slab TP GEMMs."""
    batches = [int(b) for b in strahler["batches"]]
    xtick_bs = [b for b in [1, 4, 16, 64, 256, 1024, 4096] if b in batches]
    blocks = [
        ("qwen3_8b_o_proj_4096x4096", "Attention O-Proj · 4,096 × 4,096"),
        ("qwen3_8b_down_proj_12288x4096", "MLP Down-Proj · 12,288 × 4,096"),
    ]

    def extract_panel(chip: str, shape: str) -> tuple[list[dict[str, float | None]], str]:
        arms = strahler[chip]["shapes"][shape]["arms"]
        tbik_key = "tbik_cuda_hopper" if "tbik_cuda_hopper" in arms else "tbik_triton"
        rows: list[dict[str, float | None]] = []
        for b in batches:
            bk = str(b)
            rows.append({
                "B": float(b),
                "cublas": arms["stock_cublas"]["by_batch"][bk]["cold_tflops"],
                "same_tp": arms["ours_single_gpu"]["by_batch"][bk]["cold_tflops"],
                "naive_kl0": arms["old_tp_butterfly_16slab"]["by_batch"][bk]["cold_tflops"],
                "tbik": arms[tbik_key]["by_batch"][bk]["cold_tflops"],
                "ours": arms["strahler_tp_16slab"]["by_batch"][bk]["cold_tflops"],
            })
        if chip == "h100":
            cb_flips = arms["stock_cublas"]["total_flips_vs_B4096"]
            nv_flips = arms["old_tp_butterfly_16slab"]["total_flips_vs_B4096"]
            tb_flips = arms[tbik_key]["total_flips_vs_B4096"]
            ou_flips = arms["strahler_tp_16slab"]["total_flips_vs_B4096"]
            sub = (
                f'batch flips: <tspan fill="{C_CROSS if cb_flips else C_MUTED}">cuBLAS {cb_flips:,}</tspan>'
                f' · <tspan fill="{C_MUTED}">naive KL=0 {nv_flips}</tspan>'
                f' · <tspan fill="{C_MUTED}">TBIK {tb_flips}</tspan>'
                f' · <tspan fill="{C_MUTED}">ours {ou_flips}</tspan>'
            )
        else:
            cc = strahler["cross_chip_h100_vs_b200_parity"][shape]
            tb_cc = tbik_cmp["cross_chip_h100_vs_b200_parity"][shape]["tbik_h100_cuda_vs_b200_triton"]
            cb_mis = len(cc["stock_cublas"]["mismatched_batches"])
            tb_mis = len(tb_cc["mismatched_batches"])
            ou_mis = len(cc["strahler_tp_16slab"]["mismatched_batches"])
            n_b = len(batches)
            sub = (
                f'H100 ≠ B200 batches: <tspan fill="{C_CROSS if cb_mis else C_MUTED}">cuBLAS {cb_mis}/{n_b}</tspan>'
                f' · <tspan fill="{C_CROSS if tb_mis else C_MUTED}">TBIK {tb_mis}/{n_b}</tspan>'
                f' · <tspan fill="{C_MUTED}">ours {ou_mis}/{n_b}</tspan>'
            )
        return rows, sub

    def panel_svg(rows: list[dict[str, float | None]], title: str, subtitle: str,
                  x0: float, y0: float, pw: float, ph: float) -> str:
        xmin, xmax = math.log2(batches[0]), math.log2(batches[-1])
        vmax = max(
            max(float(r["cublas"]), float(r["same_tp"]), float(r["ours"]), float(r["tbik"]), float(r["naive_kl0"]))
            for r in rows
        )
        ymax, yticks = nice_ceil(vmax)

        def sx(b: float) -> float:
            return x0 + (math.log2(b) - xmin) / max(xmax - xmin, 1.0) * pw

        def sy(v: float) -> float:
            return y0 + ph - (v / ymax) * ph

        parts = [
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 38}" font-size="18" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">{title}</text>',
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 18}" font-size="12.5" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">{subtitle}</text>',
        ]
        for yt in yticks:
            yy = sy(yt)
            parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_AXIS if yt == 0 else C_GRID}" stroke-width="1"/>')
            parts.append(f'<text x="{x0 - 10}" y="{yy + 4.5:.1f}" font-size="12" fill="{C_MUTED}" text-anchor="end" font-family="{FONT}">{yt:,}</text>')
        parts.append(f'<text x="{x0 - 52}" y="{y0 + ph/2:.1f}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic" transform="rotate(-90 {x0-52} {y0+ph/2:.1f})">TFLOP/s</text>')

        for b in xtick_bs:
            xx = sx(b)
            parts.append(f'<line x1="{xx:.1f}" y1="{y0+ph}" x2="{xx:.1f}" y2="{y0+ph+5}" stroke="#b8b8b8" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{y0+ph+21}" font-size="12" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}">{b}</text>')
        parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0+ph+44}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">Batch size</text>')

        def poly(key: str) -> str:
            return " ".join(f"{sx(float(r['B'])):.1f},{sy(float(r[key])):.1f}" for r in rows)

        band = poly("ours") + " " + " ".join(f"{sx(float(r['B'])):.1f},{sy(float(r['naive_kl0'])):.1f}" for r in reversed(rows))
        parts.append(f'<polygon points="{band}" fill="{C_OURS}" fill-opacity="0.08" stroke="none"/>')

        parts.append(f'<polyline points="{poly("cublas")}" fill="none" stroke="{C_STOCK}" stroke-width="1.8" stroke-dasharray="5 4" stroke-linejoin="round"/>')
        parts.append(f'<polyline points="{poly("same_tp")}" fill="none" stroke="{C_OURS}" stroke-width="2.1" stroke-dasharray="6 3.5" stroke-linejoin="round"/>')
        parts.append(f'<polyline points="{poly("tbik")}" fill="none" stroke="{C_TIS}" stroke-width="1.8" stroke-dasharray="2.5 2.5" stroke-linejoin="round"/>')
        parts.append(f'<polyline points="{poly("naive_kl0")}" fill="none" stroke="{C_FIXED}" stroke-width="2.2" stroke-linejoin="round"/>')
        parts.append(f'<polyline points="{poly("ours")}" fill="none" stroke="{C_OURS}" stroke-width="2.6" stroke-linejoin="round"/>')

        for r in rows:
            xx = sx(float(r["B"]))
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["cublas"])):.1f}" r="2.8" fill="#fff" stroke="{C_STOCK}" stroke-width="1.4"/>')
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["same_tp"])):.1f}" r="3.1" fill="#fff" stroke="{C_OURS}" stroke-width="1.7"/>')
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["tbik"])):.1f}" r="2.7" fill="{C_TIS}"/>')
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["naive_kl0"])):.1f}" r="3.1" fill="{C_FIXED}"/>')
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["ours"])):.1f}" r="3.6" fill="{C_OURS}"/>')

        last = rows[-1]
        ex = sx(float(last["B"])) + 9
        labels = spread_labels([
            (sy(float(last["cublas"])), f'<tspan fill="{C_STOCK}">{float(last["cublas"]):,.0f}</tspan>'),
            (sy(float(last["same_tp"])), f'<tspan fill="{C_OURS}">{float(last["same_tp"]):,.0f}</tspan>'),
            (sy(float(last["ours"])), f'<tspan fill="{C_OURS}" font-weight="bold">{float(last["ours"]):,.0f}</tspan>'),
            (sy(float(last["tbik"])), f'<tspan fill="{C_TIS}">{float(last["tbik"]):,.0f}</tspan>'),
            (sy(float(last["naive_kl0"])), f'<tspan fill="{C_FIXED}">{float(last["naive_kl0"]):,.0f}</tspan>'),
        ], gap=14.0)
        for y, s in labels:
            parts.append(f'<text x="{ex:.1f}" y="{y+4:.1f}" font-size="11.5" font-family="{FONT}">{s}</text>')
        return "\n".join(parts)

    W, H = 1100, 944
    legend_entries = [
        (f'<line x1="0" y1="0" x2="25" y2="0" stroke="{C_STOCK}" stroke-width="2" stroke-dasharray="5 4"/>'
         f'<circle cx="12.5" cy="0" r="2.8" fill="#fff" stroke="{C_STOCK}" stroke-width="1.4"/>',
         "cuBLAS (stock, non-deterministic)", False),
        (f'<line x1="0" y1="0" x2="25" y2="0" stroke="{C_OURS}" stroke-width="2.1" stroke-dasharray="6 3.5"/>'
         f'<circle cx="12.5" cy="0" r="3.1" fill="#fff" stroke="{C_OURS}" stroke-width="1.7"/>',
         "Ours: same TP degree (H100 = B200)", False),
        (f'<line x1="0" y1="0" x2="25" y2="0" stroke="{C_OURS}" stroke-width="2.6"/>'
         f'<circle cx="12.5" cy="0" r="3.5" fill="{C_OURS}"/>',
         "Ours: cross-TP 16-slab (TP ∈ {1..16}, H100 = B200)", True),
        (f'<line x1="0" y1="0" x2="25" y2="0" stroke="{C_TIS}" stroke-width="1.9" stroke-dasharray="2.5 2.5"/>'
         f'<circle cx="12.5" cy="0" r="2.7" fill="{C_TIS}"/>',
         "TBIK 16-slab (H100 CuTe BF16 fold / B200 Triton)", False),
        (f'<line x1="0" y1="0" x2="25" y2="0" stroke="{C_FIXED}" stroke-width="2.2"/>'
         f'<circle cx="12.5" cy="0" r="3.1" fill="{C_FIXED}"/>',
         "Naive KL = 0 (Part 1 Triton 16-slab TP)", False),
    ]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
        legend_2x2_svg(82, 956, 22, legend_entries),
    ]
    html_traces: list[dict] = []
    for i, (shape, heading) in enumerate(blocks):
        h_rows, h_sub = extract_panel("h100", shape)
        b_rows, b_sub = extract_panel("b200", shape)
        top = 104 + i * 422
        if i:
            svg.append(f'<line x1="40" y1="{top - 8}" x2="{W-40}" y2="{top - 8}" stroke="#e5e5e5" stroke-width="1"/>')
        svg.append(f'<text x="40" y="{top + 22}" font-size="16" fill="{C_INK}" font-family="{FONT}">{heading}</text>')
        svg.append(f'<line x1="550" y1="{top + 42}" x2="550" y2="{top + 394}" stroke="#ececec" stroke-width="1"/>')
        svg.append(panel_svg(h_rows, "H100", h_sub, 82, top + 100, 362, 240))
        svg.append(panel_svg(b_rows, "B200", b_sub, 632, top + 100, 362, 240))
        if i == 1:
            for idx, rows in enumerate((h_rows, b_rows)):
                sfx = "" if idx == 0 else "2"
                bs = [r["B"] for r in rows]
                for key, name, col, dash, width in [
                    ("cublas", "cuBLAS (stock)", C_STOCK, "dash", 2.0),
                    ("same_tp", "Ours: same TP degree", C_OURS, "dash", 2.2),
                    ("ours", "Ours: cross-TP 16-slab", C_OURS, "solid", 2.8),
                    ("tbik", "TBIK 16-slab", C_TIS, "dot", 2.0),
                    ("naive_kl0", "Naive KL = 0 (v1 Triton TP)", C_FIXED, "solid", 2.2),
                ]:
                    html_traces.append({
                        "x": bs, "y": [r[key] for r in rows],
                        "name": name, "legendgroup": key, "showlegend": idx == 0,
                        "mode": "lines+markers", "line": {"color": col, "width": width, "dash": dash},
                        "xaxis": f"x{sfx}", "yaxis": f"y{sfx}",
                    })
    svg.append("</svg>")
    write_dual_svg("fig7_part2_strahler_tp.svg", "nondeterminism-fig-strahler-tp.svg", svg)

    layout = {
        "font": {"family": FONT, "color": C_INK},
        "paper_bgcolor": "#fff", "plot_bgcolor": "#fff",
        "legend": {"orientation": "h", "x": 0.5, "xanchor": "center", "y": 1.15},
        "grid": {"rows": 1, "columns": 2, "pattern": "independent"},
        "xaxis": {"title": "Batch size (12,288 × 4,096)", "type": "log", "gridcolor": C_GRID},
        "yaxis": {"title": "H100 TFLOP/s", "gridcolor": C_GRID, "rangemode": "tozero"},
        "xaxis2": {"title": "Batch size (12,288 × 4,096)", "type": "log", "gridcolor": C_GRID},
        "yaxis2": {"title": "B200 TFLOP/s", "gridcolor": C_GRID, "rangemode": "tozero"},
        "margin": {"t": 75, "b": 55, "l": 65, "r": 25},
    }
    write_plotly_html(HTML_DIR / "fig7_part2_strahler_tp.html", "Horton-Strahler 16-Slab TP GEMM", "strahler_plot", html_traces, layout)


def generate_part2_mla_figure(mla: dict, mla_bos: dict) -> None:
    """2x2 H100 | B200 MLA figure: 32K absorbed decode (top) + 1K..16K single-layer checkpointed step (bottom)."""
    part_a = mla["part_a_deepseek_v3_mla"]

    dec_bs = [1, 4, 8, 16]
    pref_ss = [1024, 4096, 16384]

    def decode_panel(chip: str, title: str, x0: float, y0: float, pw: float, ph: float) -> str:
        d = part_a[chip]["decode"]
        p16 = part_a[chip]["prefill"]["S_16384"]
        rows = [d[f"B{b}_Skv32768"] for b in dec_bs]
        yticks = [100, 200, 500, 1000, 2000, 5000, 15000]
        lmin, lmax = math.log10(100.0), math.log10(20000.0)
        xmin, xmax = math.log2(dec_bs[0]), math.log2(dec_bs[-1])

        def sx(b: float) -> float:
            return x0 + (math.log2(b) - xmin) / (xmax - xmin) * pw

        def sy(us: float) -> float:
            return y0 + ph - (math.log10(us) - lmin) / (lmax - lmin) * ph

        max_sp = max(r["speedup_vs_unsplit"] for r in rows)
        flip_pct = p16["uncomp_bf16_flip_pct_vs_absorbed"]
        subtitle = (
            f'vs absorbed flips: <tspan fill="{C_CROSS}">stock uncomp {flip_pct:.1f}%</tspan>'
            f' · <tspan fill="{C_MUTED}">ours 0 (up to {max_sp:.1f}× vs unsplit)</tspan>'
        )
        parts = [
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 38}" font-size="18" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">{title}</text>',
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 18}" font-size="12.5" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">{subtitle}</text>',
        ]
        for yt in yticks:
            yy = sy(float(yt))
            lbl = f"{yt//1000}k" if yt >= 5000 else f"{yt:,}"
            parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_AXIS if yt == 100 else C_GRID}" stroke-width="1"/>')
            parts.append(f'<text x="{x0 - 10}" y="{yy + 4.5:.1f}" font-size="12" fill="{C_MUTED}" text-anchor="end" font-family="{FONT}">{lbl}</text>')
        parts.append(f'<text x="{x0 - 50}" y="{y0 + ph/2:.1f}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic" transform="rotate(-90 {x0-50} {y0+ph/2:.1f})">Decode latency (µs)</text>')

        for b in dec_bs:
            xx = sx(float(b))
            parts.append(f'<line x1="{xx:.1f}" y1="{y0+ph}" x2="{xx:.1f}" y2="{y0+ph+5}" stroke="#b8b8b8" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{y0+ph+21}" font-size="12" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}">{b}</text>')
        parts.append(
            f'<text x="{x0 + pw/2:.1f}" y="{y0+ph+44}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">'
            f'Batch size (S<tspan dy="3" font-size="9.5">kv</tspan><tspan dy="-3"> = 32,768)</tspan></text>'
        )

        def poly(key: str, subset: list[dict]) -> str:
            return " ".join(f"{sx(float(r['B'])):.1f},{sy(float(r[key])):.1f}" for r in subset)

        band = poly("unsplit_absorbed_us", rows) + " " + " ".join(
            f"{sx(float(r['B'])):.1f},{sy(float(r['ours_split2048_us'])):.1f}" for r in reversed(rows)
        )
        parts.append(f'<polygon points="{band}" fill="{C_OURS}" fill-opacity="0.08" stroke="none"/>')

        uncomp_rows = [r for r in rows if r["uncomp_decode_us"] is not None]
        if uncomp_rows:
            parts.append(f'<polyline points="{poly("uncomp_decode_us", uncomp_rows)}" fill="none" stroke="{C_STOCK}" stroke-width="1.8" stroke-dasharray="5 4" stroke-linejoin="round"/>')
            parts.extend(
                f'<circle cx="{sx(float(r["B"])):.1f}" cy="{sy(float(r["uncomp_decode_us"])):.1f}" r="2.8" fill="#fff" stroke="{C_STOCK}" stroke-width="1.4"/>'
                for r in uncomp_rows
            )
            u_last = uncomp_rows[-1]
            parts.append(
                f'<text x="{sx(float(u_last["B"])) + 8:.1f}" y="{sy(float(u_last["uncomp_decode_us"])) + 4:.1f}" '
                f'font-size="11" fill="{C_STOCK}" font-family="{FONT}">{float(u_last["uncomp_decode_us"]):,.0f} (uncomp B=4)</text>'
            )

        parts.append(f'<polyline points="{poly("unsplit_absorbed_us", rows)}" fill="none" stroke="{C_FIXED}" stroke-width="2.2" stroke-linejoin="round"/>')
        parts.append(f'<polyline points="{poly("triton_split2048_us", rows)}" fill="none" stroke="{C_TIS}" stroke-width="1.8" stroke-dasharray="2.5 2.5" stroke-linejoin="round"/>')
        parts.append(f'<polyline points="{poly("ours_split2048_us", rows)}" fill="none" stroke="{C_OURS}" stroke-width="2.6" stroke-linejoin="round"/>')

        for r in rows:
            xx = sx(float(r["B"]))
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["unsplit_absorbed_us"])):.1f}" r="3.1" fill="{C_FIXED}"/>')
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["triton_split2048_us"])):.1f}" r="2.7" fill="{C_TIS}"/>')
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["ours_split2048_us"])):.1f}" r="3.6" fill="{C_OURS}"/>')

        last = rows[-1]
        ex = sx(float(last["B"])) + 9
        labels = spread_labels([
            (sy(float(last["unsplit_absorbed_us"])), f'<tspan fill="{C_FIXED}">{float(last["unsplit_absorbed_us"]):,.0f}</tspan>'),
            (sy(float(last["triton_split2048_us"])), f'<tspan fill="{C_TIS}">{float(last["triton_split2048_us"]):,.0f}</tspan>'),
            (sy(float(last["ours_split2048_us"])), f'<tspan fill="{C_OURS}" font-weight="bold">{float(last["ours_split2048_us"]):,.0f}</tspan>'),
        ], gap=14.0)
        for y, s in labels:
            parts.append(f'<text x="{ex:.1f}" y="{y+4:.1f}" font-size="11.5" font-family="{FONT}">{s}</text>')
        return "\n".join(parts)

    def train_panel(chip: str, title: str, x0: float, y0: float, pw: float, ph: float) -> str:
        pr = mla_bos[chip]["layer_benchmarks"]
        rows = [pr[f"S_{s}"] for s in pref_ss]
        yticks = [1, 3, 10, 30, 100, 300, 1000]
        lmin, lmax = math.log10(0.8), math.log10(1350.0)
        xmin, xmax = math.log2(pref_ss[0]), math.log2(pref_ss[-1])

        def sx(s: float) -> float:
            return x0 + (math.log2(s) - xmin) / (xmax - xmin) * pw

        def sy(ms: float) -> float:
            return y0 + ph - (math.log10(ms) - lmin) / (lmax - lmin) * ph

        sp16 = rows[-1]["speedup_ours_4f_vs_sym_absorbed_4f"]
        flip16 = rows[-1]["stock_uncomp_vs_absorbed_bf16_flip_pct"]
        subtitle = (
            f'16K layer flips: <tspan fill="{C_CROSS}">stock {flip16:.1f}%</tspan>'
            f' · <tspan fill="{C_MUTED}">ours 0 ({sp16:.1f}× vs sym absorbed)</tspan>'
        )

        parts = [
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 38}" font-size="18" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">{title}</text>',
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 18}" font-size="12.5" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">{subtitle}</text>',
        ]
        for yt in yticks:
            yy = sy(float(yt))
            parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_AXIS if yt == 1 else C_GRID}" stroke-width="1"/>')
            parts.append(f'<text x="{x0 - 10}" y="{yy + 4.5:.1f}" font-size="12" fill="{C_MUTED}" text-anchor="end" font-family="{FONT}">{yt:,}</text>')
        parts.append(f'<text x="{x0 - 50}" y="{y0 + ph/2:.1f}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic" transform="rotate(-90 {x0-50} {y0+ph/2:.1f})">Layer step (ms)</text>')

        s_labels = {1024: "1K", 4096: "4K", 16384: "16K"}
        for s in pref_ss:
            xx = sx(float(s))
            parts.append(f'<line x1="{xx:.1f}" y1="{y0+ph}" x2="{xx:.1f}" y2="{y0+ph+5}" stroke="#b8b8b8" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{y0+ph+21}" font-size="12" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}">{s_labels[s]}</text>')
        parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0+ph+44}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">Sequence length</text>')

        def poly(key: str) -> str:
            return " ".join(f"{sx(float(r['S'])):.1f},{sy(float(r[key])):.1f}" for r in rows)

        band = poly("sym_absorbed_ckpt_4f_ms") + " " + " ".join(
            f"{sx(float(r['S'])):.1f},{sy(float(r['ours_zero_cache_ckpt_4f_ms'])):.1f}" for r in reversed(rows)
        )
        parts.append(f'<polygon points="{band}" fill="{C_OURS}" fill-opacity="0.08" stroke="none"/>')

        parts.append(f'<polyline points="{poly("stock_uncomp_ckpt_5f_verl_ms")}" fill="none" stroke="{C_STOCK}" stroke-width="1.8" stroke-dasharray="5 4" stroke-linejoin="round"/>')
        parts.append(f'<polyline points="{poly("sym_absorbed_ckpt_4f_ms")}" fill="none" stroke="{C_FIXED}" stroke-width="2.2" stroke-linejoin="round"/>')
        parts.append(f'<polyline points="{poly("ours_zero_cache_ckpt_4f_ms")}" fill="none" stroke="{C_OURS}" stroke-width="2.6" stroke-linejoin="round"/>')

        for r in rows:
            xx = sx(float(r["S"]))
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["stock_uncomp_ckpt_5f_verl_ms"])):.1f}" r="2.8" fill="#fff" stroke="{C_STOCK}" stroke-width="1.4"/>')
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["sym_absorbed_ckpt_4f_ms"])):.1f}" r="3.1" fill="{C_FIXED}"/>')
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(float(r["ours_zero_cache_ckpt_4f_ms"])):.1f}" r="3.6" fill="{C_OURS}"/>')

        last = rows[-1]
        ex = sx(float(last["S"])) + 9
        labels = spread_labels([
            (sy(float(last["sym_absorbed_ckpt_4f_ms"])), f'<tspan fill="{C_FIXED}">{float(last["sym_absorbed_ckpt_4f_ms"]):,.0f}</tspan>'),
            (sy(float(last["ours_zero_cache_ckpt_4f_ms"])), f'<tspan fill="{C_OURS}" font-weight="bold">{float(last["ours_zero_cache_ckpt_4f_ms"]):,.0f}</tspan>'),
            (sy(float(last["stock_uncomp_ckpt_5f_verl_ms"])), f'<tspan fill="{C_STOCK}">{float(last["stock_uncomp_ckpt_5f_verl_ms"]):,.0f}</tspan>'),
        ], gap=14.0)
        for y, s in labels:
            parts.append(f'<text x="{ex:.1f}" y="{y+4:.1f}" font-size="11.5" font-family="{FONT}">{s}</text>')
        return "\n".join(parts)

    W, H = 1100, 920
    legend_entries = [
        (f'<line x1="0" y1="0" x2="25" y2="0" stroke="{C_STOCK}" stroke-width="2" stroke-dasharray="5 4"/>'
         f'<circle cx="12.5" cy="0" r="2.8" fill="#fff" stroke="{C_STOCK}" stroke-width="1.4"/>',
         "Stock uncompressed MLA (52–62% flips vs absorbed)", False),
        (f'<line x1="0" y1="0" x2="25" y2="0" stroke="{C_OURS}" stroke-width="2.6"/>'
         f'<circle cx="12.5" cy="0" r="3.5" fill="{C_OURS}"/>',
         "Ours: CUDA Split-KV decode + Zero-cache asymmetric step (KL = 0)", True),
        (f'<line x1="0" y1="0" x2="25" y2="0" stroke="{C_FIXED}" stroke-width="2.2"/>'
         f'<circle cx="12.5" cy="0" r="3.1" fill="{C_FIXED}"/>',
         "Naive KL = 0 (unsplit decode / symmetric absorbed step)", False),
        (f'<line x1="0" y1="0" x2="25" y2="0" stroke="{C_TIS}" stroke-width="1.9" stroke-dasharray="2.5 2.5"/>'
         f'<circle cx="12.5" cy="0" r="2.7" fill="{C_TIS}"/>',
         "Triton Split-KV absorbed decode (KL = 0)", False),
    ]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
        legend_2x2_svg(82, 956, 22, legend_entries),
        f'<text x="40" y="102" font-size="16" fill="{C_INK}" font-family="{FONT}">Absorbed Decode · DeepSeek-V3 MLA</text>',
        '<line x1="550" y1="122" x2="550" y2="474" stroke="#ececec" stroke-width="1"/>',
        decode_panel("h100", "H100", 82, 180, 352, 240),
        decode_panel("b200", "B200", 632, 180, 352, 240),
        f'<line x1="40" y1="494" x2="{W-40}" y2="494" stroke="#e5e5e5" stroke-width="1"/>',
        f'<text x="40" y="524" font-size="16" fill="{C_INK}" font-family="{FONT}">Single-Layer Checkpointed Training Step · DeepSeek-V3 MLA</text>',
        '<line x1="550" y1="544" x2="550" y2="896" stroke="#ececec" stroke-width="1"/>',
        train_panel("h100", "H100", 82, 602, 352, 240),
        train_panel("b200", "B200", 632, 602, 352, 240),
        "</svg>",
    ]
    write_dual_svg("fig8_part2_mla.svg", "nondeterminism-fig-mla.svg", svg)

    traces = []
    for idx, chip in enumerate(("h100", "b200")):
        sfx = "" if idx == 0 else "2"
        rows = [mla_bos[chip]["layer_benchmarks"][f"S_{s}"] for s in pref_ss]
        for key, name, col, dash, width in [
            ("stock_uncomp_ckpt_5f_verl_ms", "Stock uncompressed step (52–62% flips)", C_STOCK, "dash", 2.0),
            ("sym_absorbed_ckpt_4f_ms", "Naive KL = 0 (symmetric absorbed step)", C_FIXED, "solid", 2.2),
            ("ours_zero_cache_ckpt_4f_ms", "Ours: Zero-cache asymmetric CUDA step (KL = 0)", C_OURS, "solid", 2.8),
        ]:
            traces.append({
                "x": pref_ss, "y": [r[key] for r in rows],
                "name": name, "legendgroup": key, "showlegend": idx == 0,
                "mode": "lines+markers", "line": {"color": col, "width": width, "dash": dash},
                "xaxis": f"x{sfx}", "yaxis": f"y{sfx}",
            })
    layout = {
        "font": {"family": FONT, "color": C_INK},
        "paper_bgcolor": "#fff", "plot_bgcolor": "#fff",
        "legend": {"orientation": "h", "x": 0.5, "xanchor": "center", "y": 1.15},
        "grid": {"rows": 1, "columns": 2, "pattern": "independent"},
        "xaxis": {"title": "Sequence length", "type": "log", "gridcolor": C_GRID},
        "yaxis": {"title": "H100 layer step (ms)", "type": "log", "gridcolor": C_GRID},
        "xaxis2": {"title": "Sequence length", "type": "log", "gridcolor": C_GRID},
        "yaxis2": {"title": "B200 layer step (ms)", "type": "log", "gridcolor": C_GRID},
        "margin": {"t": 75, "b": 55, "l": 65, "r": 25},
    }
    write_plotly_html(HTML_DIR / "fig8_part2_mla.html", "DeepSeek-V3 MLA Training & Decode", "mla_plot", traces, layout)


def _render_dual_hbar_band(
    svg: list[str],
    traces: list[dict],
    arms: list[tuple],
    panels: list[tuple[str, dict, float, float, float, list[int]]],
    *,
    y0: float,
    row_h: float,
    bar_h: float,
    x_lbl: float = 246.0,
    val_fmt: str = "{:,.0f}",
    xtick_k: bool = False,
    axis_start: int = 1,
    trace_prefix: str = "",
    hdr_dy: float = 18.0,
    hdr_fs: float = 16.5,
    lbl_fs: float = 12.8,
    sub_fs: float = 10.6,
    val_fs: float = 11.3,
    badge_fs: float = 10.5,
    val_dy: float = 16.5,
    xlab_dy: float = 40.0,
    xlab_fs: float = 12.2,
) -> None:
    """Render one shared-label dual-chip (H100 | B200) horizontal bar band into `svg` and `traces`."""
    ph = len(arms) * row_h - (row_h - bar_h)
    for i, (main_lbl, sub_lbl, _get, _fill, _stroke, _dash, is_bold, _badge) in enumerate(arms):
        ry = y0 + i * row_h
        weight = ' font-weight="bold"' if is_bold else ""
        svg.append(
            f'<text x="{x_lbl}" y="{ry + 10.8:.1f}" font-size="{lbl_fs}" fill="{C_INK}" '
            f'text-anchor="end" font-family="{FONT}"{weight}>{main_lbl}</text>'
        )
        svg.append(
            f'<text x="{x_lbl}" y="{ry + 25.0:.1f}" font-size="{sub_fs}" fill="{C_MUTED}" '
            f'text-anchor="end" font-family="{FONT}" font-style="italic">{sub_lbl}</text>'
        )

    for p_idx, (title, tr, x0, pw, xmax, xticks) in enumerate(panels):
        svg.append(
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - hdr_dy:.1f}" font-size="{hdr_fs}" fill="{C_INK}" '
            f'text-anchor="middle" font-family="{FONT}">{title}</text>'
        )
        for xt in xticks:
            xx = x0 + (xt / xmax) * pw
            svg.append(
                f'<line x1="{xx:.1f}" y1="{y0 - 6:.1f}" x2="{xx:.1f}" y2="{y0 + ph + 4:.1f}" '
                f'stroke="{C_AXIS if xt == 0 else C_GRID}" stroke-width="1"/>'
            )
            lbl = ("0" if xt == 0 else f"{xt//1000}k") if xtick_k else str(xt)
            svg.append(
                f'<text x="{xx:.1f}" y="{y0 + ph + 20.5:.1f}" font-size="11.5" fill="{C_MUTED}" '
                f'text-anchor="middle" font-family="{FONT}">{lbl}</text>'
            )
        svg.append(
            f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + xlab_dy:.1f}" font-size="{xlab_fs}" fill="{C_MUTED}" '
            f'text-anchor="middle" font-family="{FONT}" font-style="italic">Step latency (ms)</text>'
        )

        y_names, x_vals, bar_cols = [], [], []
        for i, (main_lbl, _sub, getter, fill, stroke, dash, is_bold, badge_fn) in enumerate(arms):
            ry = y0 + i * row_h
            val = float(getter(tr) if callable(getter) else tr[getter])
            bw = (val / xmax) * pw
            svg.append(
                f'<rect x="{x0:.1f}" y="{ry:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="2.5" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"{dash}/>'
            )
            badge_txt, badge_col = badge_fn(tr)
            weight = ' font-weight="bold"' if is_bold else ""
            val_col = C_OURS if is_bold else C_INK
            svg.append(
                f'<text x="{x0 + bw + 7:.1f}" y="{ry + val_dy:.1f}" font-size="{val_fs}" font-family="{FONT}">'
                f'<tspan fill="{val_col}"{weight}>{val_fmt.format(val)} ms</tspan>'
                f' <tspan fill="{badge_col}" font-size="{badge_fs}">· {badge_txt}</tspan></text>'
            )
            y_names.append(main_lbl)
            x_vals.append(val)
            bar_cols.append(C_STOCK if fill in ("#f3f3f3", "#ebebeb") else fill)

        axis_idx = axis_start + p_idx
        sfx = "" if axis_idx == 1 else str(axis_idx)
        t_name = f"{trace_prefix} ({title})" if trace_prefix else title
        traces.append({
            "type": "bar", "orientation": "h",
            "y": list(reversed(y_names)), "x": list(reversed(x_vals)),
            "marker": {"color": list(reversed(bar_cols))},
            "name": t_name, "showlegend": False,
            "xaxis": f"x{sfx}", "yaxis": f"y{sfx}",
        })


def generate_part2_swa_figure(swa: dict) -> None:
    """Shared-label dual-chip horizontal bar chart for 32K 36-layer SWA chunked training."""
    h_tr = swa["h100"]["training_32k_bakeoff"]
    b_tr = swa["b200"]["training_32k_bakeoff"]
    cfg = h_tr["config"]

    arms = [
        (
            "Stock unchunked 32K",
            "non-deterministic · full 32K HBM",
            lambda tr: tr["ideal_monolithic_4f"]["stock_cublas_linear_triton_swa_step_ms"],
            "#f3f3f3", C_STOCK, ' stroke-dasharray="4 3"', False,
            lambda _tr: ("KL &gt; 0", C_MUTED),
        ),
        (
            "Naive chunked replay (R = W)",
            "+22% halo tokens · breaks causal cone",
            lambda tr: tr["naive_bounded_replay_R1024"]["step_ms"],
            "#f7b8b4", C_CROSS, "", False,
            lambda tr: (f'{tr["naive_bounded_replay_R1024"]["fwd_u16_flip_pct"]:.1f}% flips', C_CROSS),
        ),
        (
            "Naive KL = 0 frustum (L × W)",
            f'+{h_tr["full_frustum_replay_LxW"]["replay_token_overhead_pct"]:.0f}% replayed tokens · 0 flips',
            lambda tr: tr["full_frustum_replay_LxW"]["step_ms"],
            "#f1c97d", C_FIXED, "", False,
            lambda _tr: ("0 flips", C_FIXED),
        ),
        (
            "Ours: Two-Sweep (det. bwd + offload)",
            "det. fwd &amp; bwd · PCIe5 offload (+1–2% vs HBM)",
            lambda tr: tr["ours_twosweep_cpu_offload"]["step_ms"],
            "#cfe0a0", C_OURS, "", False,
            lambda tr: (f'{tr["ours_twosweep_cpu_offload"]["speedup_vs_frustum_replay"]:.2f}× vs frustum', C_OURS),
        ),
        (
            "Ours: Two-Sweep (cuBLAS bwd)",
            "KL = 0 det. fwd + cuBLAS bwd · vLLM parity",
            lambda tr: tr["ours_twosweep_asymmetric_sol"]["step_ms"],
            C_OURS, C_OURS, "", True,
            lambda tr: (f'{tr["ours_twosweep_asymmetric_sol"]["speedup_vs_full_bi_frustum_replay"]:.2f}× (0 flips)', C_OURS),
        ),
    ]

    W, H = 1100, 445
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
        f'<text x="{W/2}" y="28" font-size="16.5" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">'
        f'32K Long-Context Sliding-Window Training Step ({cfg["L"]} Layers, W = {cfg["W"]:,}, {cfg["num_chunks"]} × {cfg["C"]//1024}K Chunks)</text>',
        f'<text x="{W/2}" y="49" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">'
        f'Step latency in ms (lower is faster) · Markov-blanket boundary KV cuts eliminate the L × W token-replay cone</text>',
        '<line x1="670" y1="68" x2="670" y2="424" stroke="#ececec" stroke-width="1"/>',
    ]
    panels = [
        ("H100", h_tr, 262.0, 275.0, 5200.0, [0, 1000, 2000, 3000, 4000, 5000]),
        ("B200", b_tr, 692.0, 256.0, 4000.0, [0, 1000, 2000, 3000, 4000]),
    ]
    traces: list[dict] = []
    _render_dual_hbar_band(
        svg, traces, arms, panels,
        y0=108.0, row_h=56.0, bar_h=26.0, xtick_k=True,
        hdr_dy=20.0, hdr_fs=17.0, lbl_fs=13.0, sub_fs=10.8, val_fs=11.5, badge_fs=10.8, val_dy=17.5, xlab_dy=42.0, xlab_fs=12.5,
    )
    svg.append("</svg>")
    write_dual_svg("fig9_part2_swa_32k.svg", "nondeterminism-fig-swa.svg", svg)

    layout = {
        "font": {"family": FONT, "color": C_INK},
        "paper_bgcolor": "#fff", "plot_bgcolor": "#fff",
        "grid": {"rows": 1, "columns": 2, "pattern": "independent"},
        "xaxis": {"title": "H100 Step Latency (ms)", "gridcolor": C_GRID},
        "yaxis": {"automargin": True},
        "xaxis2": {"title": "B200 Step Latency (ms)", "gridcolor": C_GRID},
        "yaxis2": {"showticklabels": False},
        "margin": {"t": 50, "b": 55, "l": 230, "r": 25},
    }
    write_plotly_html(HTML_DIR / "fig9_part2_swa_32k.html", "32K SWA Two-Sweep Training", "swa_plot", traces, layout)


def generate_part2_csa2_figure(csa2: dict) -> None:
    """Two-band shared-label dual-chip horizontal bar chart for DeepSeek-V4.1-Flash CSA2 training."""
    h_blk = csa2["h100"]["v41_flash_full_dim_block"]["S4096"]
    b_blk = csa2["b200"]["v41_flash_full_dim_block"]["S4096"]
    h_40l = csa2["h100"]["rl_training_40l_scaled"]
    b_40l = csa2["b200"]["rl_training_40l_scaled"]

    W, H = 1100, 690
    row_h, bar_h = 52.0, 24.0

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
        f'<text x="{W/2}" y="28" font-size="16.5" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">'
        f'DeepSeek-V4.1-Flash CSA2 Checkpointed Training Step (Shared-KV MQA, 890 B/tok FP4/MXFP4 + 8-Layer Tape)</text>',
        f'<text x="{W/2}" y="48" font-size="12.8" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">'
        f'Step latency in ms (lower is faster) · Shared-KV MQA eliminates MLA’s 3× forward dot-product tax</text>',
    ]

    bands = [
        (
            "Full-Dimension V4.1-Flash Block · 4K Context (d = 5,120, 64 Heads, 512-dim Shared KV, K = 512)",
            76.0,
            122.0,
            "{:.1f}",
            [
                ("Stock single-pass ckpt", "non-deterministic · KL &gt; 0", "stock_fused_ckpt_4f_ms", "#f3f3f3", C_STOCK, ' stroke-dasharray="4 3"', False,
                 lambda _d: ("KL &gt; 0", C_MUTED)),
                ("Stock veRL (+ old_log_probs)", "extra scoring forward · KL &gt; 0", "stock_fused_verl_5f_ms", "#ebebeb", C_STOCK, ' stroke-dasharray="4 3"', False,
                 lambda _d: ("KL &gt; 0", C_MUTED)),
                ("Naive KL = 0 (symmetric)", "deterministic fwd &amp; bwd · 0 flips", "symmetric_bi_ckpt_4f_ms", "#f1c97d", C_FIXED, "", False,
                 lambda _d: ("0 flips", C_FIXED)),
                ("Ours: Asymmetric taped CSA2", "KL = 0 · 8-layer tape · H100 = B200", "asymmetric_taped_ckpt_4f_ms", C_OURS, C_OURS, "", True,
                 lambda d: (f'{abs(d["asym_4f_delta_vs_stock_verl_5f_pct"]):.1f}% faster vs veRL (0 flips)', C_OURS)),
            ],
            [
                ("H100", h_blk, 262.0, 244.0, 105.0, [0, 25, 50, 75, 100]),
                ("B200", b_blk, 694.0, 236.0, 75.0, [0, 25, 50, 75]),
            ],
        ),
        (
            "Scaled 40-Layer V4.1-Flash Topology · CED RL Step (d = 1,024, 16 Heads, K = 128 · 2,048 Prompt + 128 Rollout, keep = 128)",
            396.0,
            442.0,
            "{:,.0f}",
            [
                ("Stock single-pass ckpt", "recomputes indexer in bwd · 100% fleet flips", "stock_fused_ckpt_4f_ms", "#f3f3f3", C_STOCK, ' stroke-dasharray="4 3"', False,
                 lambda _d: ("100% fleet flips", C_CROSS)),
                ("Stock veRL (+ old_log_probs)", "extra scoring forward · 100% fleet flips", "stock_fused_verl_5f_ms", "#ebebeb", C_STOCK, ' stroke-dasharray="4 3"', False,
                 lambda _d: ("100% fleet flips", C_CROSS)),
                ("Naive KL = 0 (symmetric)", "deterministic fwd &amp; bwd · 0 flips", "symmetric_bi_ckpt_4f_ms", "#f1c97d", C_FIXED, "", False,
                 lambda _d: ("0 flips", C_FIXED)),
                ("Ours: Asymmetric taped CSA2", "replays taped Top-K + t_cut · KL = 0", "asymmetric_taped_ckpt_4f_ms", C_OURS, C_OURS, "", True,
                 lambda d: (f'{abs(d["asym_overhead_vs_stock_4f_pct"]):.1f}% faster vs stock ({d["asym_4f_speedup_vs_stock_verl_5f"]:.2f}× vs veRL)', C_OURS)),
            ],
            [
                ("H100", h_40l, 262.0, 244.0, 400.0, [0, 100, 200, 300, 400]),
                ("B200", b_40l, 694.0, 236.0, 300.0, [0, 100, 200, 300]),
            ],
        ),
    ]

    traces: list[dict] = []
    for b_idx, (b_title, y_hdr, y0, fmt, arms, panels) in enumerate(bands):
        ph = len(arms) * row_h - (row_h - bar_h)
        if b_idx == 1:
            svg.append(f'<line x1="40" y1="{y_hdr - 22:.1f}" x2="{W - 40}" y2="{y_hdr - 22:.1f}" stroke="#e5e5e5" stroke-width="1"/>')
        svg.append(f'<text x="40" y="{y_hdr:.1f}" font-size="14.5" fill="{C_INK}" font-family="{FONT}">{b_title}</text>')
        svg.append(f'<line x1="674" y1="{y0 - 28:.1f}" x2="674" y2="{y0 + ph + 40:.1f}" stroke="#ececec" stroke-width="1"/>')
        _render_dual_hbar_band(
            svg, traces, arms, panels,
            y0=y0, row_h=row_h, bar_h=bar_h, val_fmt=fmt,
            axis_start=b_idx * 2 + 1, trace_prefix=b_title.split("·")[0].strip(), hdr_dy=16.0,
        )

    svg.append("</svg>")
    write_dual_svg("fig11_part2_csa2.svg", "nondeterminism-fig-csa2.svg", svg)

    layout = {
        "font": {"family": FONT, "color": C_INK},
        "paper_bgcolor": "#fff", "plot_bgcolor": "#fff",
        "grid": {"rows": 2, "columns": 2, "pattern": "independent"},
        "xaxis": {"title": "H100 4K Block (ms)", "gridcolor": C_GRID},
        "yaxis": {"automargin": True},
        "xaxis2": {"title": "B200 4K Block (ms)", "gridcolor": C_GRID},
        "yaxis2": {"showticklabels": False},
        "xaxis3": {"title": "H100 40L CED RL (ms)", "gridcolor": C_GRID},
        "yaxis3": {"automargin": True},
        "xaxis4": {"title": "B200 40L CED RL (ms)", "gridcolor": C_GRID},
        "yaxis4": {"showticklabels": False},
        "margin": {"t": 50, "b": 55, "l": 230, "r": 25},
    }
    write_plotly_html(HTML_DIR / "fig11_part2_csa2.html", "DeepSeek-V4.1-Flash CSA2 Training", "csa2_plot", traces, layout)


def generate_part2_hybrid_and_parity_figure(
    gen: dict, strahler: dict, mla: dict, mla_bos: dict, swa: dict, tp_v1: dict, csa2: dict
) -> None:
    """Gated DeltaNet Fwd+Bwd curves (H100 | B200) on top + Part 2 Fleet & Checkpoint Parity Strip below."""
    ts = [512, 1024, 2048, 4096]

    def gdn_panel(chip: str, title: str, x0: float, y0: float, pw: float, ph: float) -> tuple[str, list[dict]]:
        p1 = gen[chip]["pillar1_hybrid_ssm"]
        sp = p1["gdn_speed_B2_Hk8_Hv16_K128_V128"]
        par = p1["gdn_primal_parity"]
        rows = []
        for t in ts:
            r = sp[f"T{t}"]
            rows.append({
                "T": float(t),
                "stock": float(r["stock_wy_total_ms"]),
                "naive_kl0": float(r["primal_recurrent_fwd_ms"] + r["triton_seq_bwd_ms"]),
                "ours": float(r["asym_total_ms"]),
                "bwd_sp": float(r["bwd_speedup_wy_bf16_vs_triton_seq"]),
            })
        xmin, xmax = math.log2(ts[0]), math.log2(ts[-1])
        ymax = 26.5
        yticks = [0, 5, 10, 15, 20, 25]

        def sx(t: float) -> float:
            return x0 + (math.log2(t) - xmin) / (xmax - xmin) * pw

        def sy(ms: float) -> float:
            return y0 + ph - (ms / ymax) * ph

        flip_pct = par["stock_wy_bf16_flip_pct"]
        bwd_sp_4k = rows[-1]["bwd_sp"]
        subtitle = (
            f'decode flips: <tspan fill="{C_CROSS}">stock WY {flip_pct:.1f}%</tspan>'
            f' · <tspan fill="{C_MUTED}">ours 0 ({bwd_sp_4k:.2f}× bwd at 4K)</tspan>'
        )
        parts = [
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 38}" font-size="18" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">{title}</text>',
            f'<text x="{x0 + pw/2:.1f}" y="{y0 - 18}" font-size="12.5" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">{subtitle}</text>',
        ]
        for yt in yticks:
            yy = sy(float(yt))
            parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{C_AXIS if yt == 0 else C_GRID}" stroke-width="1"/>')
            parts.append(f'<text x="{x0 - 10}" y="{yy + 4.5:.1f}" font-size="12" fill="{C_MUTED}" text-anchor="end" font-family="{FONT}">{yt}</text>')
        parts.append(f'<text x="{x0 - 46}" y="{y0 + ph/2:.1f}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic" transform="rotate(-90 {x0-46} {y0+ph/2:.1f})">Fwd + Bwd (ms)</text>')

        for t in ts:
            xx = sx(float(t))
            parts.append(f'<line x1="{xx:.1f}" y1="{y0+ph}" x2="{xx:.1f}" y2="{y0+ph+5}" stroke="#b8b8b8" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{y0+ph+21}" font-size="12" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}">{t:,}</text>')
        parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0+ph+44}" font-size="13" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}" font-style="italic">Sequence length</text>')

        # Shade only where Ours beats Naive KL = 0 (interpolating any crossover, e.g., H100 T=512 -> T=1024).
        win_top: list[tuple[float, float]] = []
        win_bot: list[tuple[float, float]] = []
        for idx_r, r in enumerate(rows):
            if idx_r > 0 and (rows[idx_r - 1]["ours"] > rows[idx_r - 1]["naive_kl0"]) != (r["ours"] > r["naive_kl0"]):
                r0, r1 = rows[idx_r - 1], r
                d0 = r0["naive_kl0"] - r0["ours"]
                d1 = r1["naive_kl0"] - r1["ours"]
                f = d0 / (d0 - d1)
                xc = sx(r0["T"]) + f * (sx(r1["T"]) - sx(r0["T"]))
                yc = sy(r0["naive_kl0"]) + f * (sy(r1["naive_kl0"]) - sy(r0["naive_kl0"]))
                win_top.append((xc, yc))
                win_bot.append((xc, yc))
            if r["ours"] <= r["naive_kl0"]:
                win_top.append((sx(r["T"]), sy(r["naive_kl0"])))
                win_bot.append((sx(r["T"]), sy(r["ours"])))
        if len(win_top) >= 2:
            band = " ".join(f"{x:.1f},{y:.1f}" for x, y in win_top + win_bot[::-1])
            parts.append(f'<polygon points="{band}" fill="{C_OURS}" fill-opacity="0.08" stroke="none"/>')

        def poly(key: str) -> str:
            return " ".join(f"{sx(r['T']):.1f},{sy(r[key]):.1f}" for r in rows)

        parts.append(f'<polyline points="{poly("stock")}" fill="none" stroke="{C_STOCK}" stroke-width="1.8" stroke-dasharray="5 4" stroke-linejoin="round"/>')
        parts.append(f'<polyline points="{poly("naive_kl0")}" fill="none" stroke="{C_FIXED}" stroke-width="2.2" stroke-linejoin="round"/>')
        parts.append(f'<polyline points="{poly("ours")}" fill="none" stroke="{C_OURS}" stroke-width="2.6" stroke-linejoin="round"/>')

        for r in rows:
            xx = sx(r["T"])
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(r["stock"]):.1f}" r="2.8" fill="#fff" stroke="{C_STOCK}" stroke-width="1.4"/>')
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(r["naive_kl0"]):.1f}" r="3.1" fill="{C_FIXED}"/>')
            parts.append(f'<circle cx="{xx:.1f}" cy="{sy(r["ours"]):.1f}" r="3.6" fill="{C_OURS}"/>')

        eag512 = sp["T512"]["hybrid_py_autograd_total_ms"]
        eag1024 = sp["T1024"]["hybrid_py_autograd_total_ms"]
        parts.append(
            f'<text x="{x0 + 10:.1f}" y="{sy(22.5) + 4.0:.1f}" font-size="11" fill="{C_MUTED}" font-style="italic" font-family="{FONT}">'
            f'eager autograd: {eag512:,.0f}–{eag1024:,.0f} ms</text>'
        )

        last = rows[-1]
        ex = sx(last["T"]) + 9
        labels = spread_labels([
            (sy(last["naive_kl0"]), f'<tspan fill="{C_FIXED}">{last["naive_kl0"]:.1f}</tspan>'),
            (sy(last["stock"]), f'<tspan fill="{C_STOCK}">{last["stock"]:.1f}</tspan>'),
            (sy(last["ours"]), f'<tspan fill="{C_OURS}" font-weight="bold">{last["ours"]:.1f}</tspan>'),
        ], gap=14.0)
        for y, s in labels:
            parts.append(f'<text x="{ex:.1f}" y="{y+4:.1f}" font-size="11.5" font-family="{FONT}">{s}</text>')
        return "\n".join(parts), rows

    def part2_parity_strip(y0: float, width_svg: float) -> str:
        """Exact-match & checkpoint-safety grid derived directly from Part 2 archived JSONs."""
        st_shapes_h = strahler["h100"]["shapes"]
        st_cc = strahler["cross_chip_h100_vs_b200_parity"]
        mla_a = mla["part_a_deepseek_v3_mla"]
        mla_grpo = mla["part_b_crosschip_h100_to_b200_grpo_30steps"]["trainer"]["arms"]
        swa_tr = swa["h100"]["training_32k_bakeoff"]
        swa_cc = swa["cross_chip_h100_vs_b200_parity"]
        p1 = gen["h100"]["pillar1_hybrid_ssm"]
        p2 = gen["h100"]["pillar2_control_tape_and_lora"]
        g_cc = gen["cross_chip_H100_vs_B200_parity"]
        csa2_cc = csa2["cross_chip_H100_vs_B200_parity"]
        csa2_h = csa2["h100"]

        groups = [
            ("Strahler 16-Slab TP", [
                ("Batch|1..4K", {
                    "stock": all(sd["arms"]["stock_cublas"]["batch_invariant_all_B"] for sd in st_shapes_h.values()),
                    "ours": all(sd["arms"]["strahler_tp_16slab"]["batch_invariant_all_B"] for sd in st_shapes_h.values()),
                }),
                ("TP|1..16", {
                    "stock": bool(tp_v1["cross_tp_x_batch_matrix"]["stock"]["cells"]["TP4_B1"]["exact_bitwise_equal"]),
                    "ours": all(
                        flips == 0
                        for bm in st_shapes_h["qwen3_8b_o_proj_4096x4096"]["tp_invariance_flips_vs_old_tp"].values()
                        for flips in bm.values()
                    ),
                }),
                ("H100 =|B200", {
                    "stock": all(v["stock_cublas"]["all_match"] for v in st_cc.values()),
                    "ours": all(v["strahler_tp_16slab"]["all_match"] for v in st_cc.values()),
                }),
            ]),
            ("Asymmetric MLA", [
                ("Decode =|Prefill", {
                    "stock": mla_a["h100"]["prefill"]["S_16384"]["uncomp_bf16_flip_pct_vs_absorbed"] == 0.0,
                    "ours": all(
                        v["dynamic_o_flips"] == 0 and v["lse_fp32_flips"] == 0
                        for v in mla_a["h100"]["decode_prefill_parity"].values()
                    )
                    and mla_bos["h100"]["layer_benchmarks"]["S_16384"]["ours_vs_sym_bf16_flips"] == 0,
                }),
                ("H100 =|B200", {
                    "stock": mla_grpo["stock_uncompressed_mla"]["total_fp32_bit_flips"] == 0,
                    "ours": bool(mla_a["cross_chip_sha256_parity"]["all_exact_match"])
                    and bool(mla_bos["all_cross_chip_exact"]),
                }),
                ("GRPO|KL = 0", {
                    "stock": mla_grpo["stock_uncompressed_mla"]["max_kl_k3"] == 0.0,
                    "ours": mla_grpo["ours_asymmetric_mla"]["total_fp32_bit_flips"] == 0,
                }),
            ]),
            ("Two-Sweep SWA", [
                ("32K|Chunked", {
                    "stock": swa_tr["naive_bounded_replay_R1024"]["fwd_u16_flips"] == 0,
                    "ours": swa_tr["ours_twosweep_asymmetric_sol"]["fwd_u16_flips"] == 0
                    and bool(swa_cc["training_32k_L36_twosweep_h100_eq_b200"]),
                }),
                ("Ring +|Sinks", {
                    "stock": None,
                    "ours": all(
                        swa_cc[k]["h100_ring17_decode_eq_b200_full_prefill"]
                        and swa_cc[k]["h100_full_prefill_eq_b200_ring17_decode"]
                        for k in ("nosinks_slab0", "sinks_slab0")
                    ),
                }),
            ]),
            ("Hybrid &amp; Tapes", [
                ("GDN &amp;|SSD", {
                    "stock": p1["gdn_primal_parity"]["stock_wy_bf16_flips_vs_decode"] == 0,
                    "ours": p1["gdn_primal_parity"]["flips_prefill_vs_1tok_solo_decode"] == 0
                    and p1["mamba2_ssd_B2_T2048_Hv16_K128_V64"]["flips_prefill_vs_1tok_decode"] == 0
                    and bool(g_cc["gdn_primal_H100_eq_B200"])
                    and bool(g_cc["mamba2_ssd_primal_H100_eq_B200"]),
                }),
                ("MoE-256|Ckpt", {
                    "stock": p2["moe_top8_E256_real_hw_drift"]["naive_checkpoint_crash_rate"] == "0/10",
                    "ours": p2["moe_top8_E256_real_hw_drift"]["taped_asymmetric_crash_rate"] == "0/10",
                }),
                ("Loop|Ckpt", {
                    "stock": p2["adaptive_loop_early_exit_real_hw_drift"]["naive_checkpoint_crash_rate"] == "0/10",
                    "ours": p2["adaptive_loop_early_exit_real_hw_drift"]["taped_asymmetric_crash_rate"] == "0/10",
                }),
                ("Sparse &amp;|LoRA", {
                    "stock": p2["sparse_attention_indexer_real_hw_drift"]["tokens_with_flipped_topk_blocks"] == 0
                    and p2["multitenant_lora_4096x4096_r32_B2048"]["stock_cublas_vs_unmerged_flip_pct"] == 0.0,
                    "ours": bool(g_cc["sparse_attn_primal_H100_eq_B200"])
                    and bool(g_cc["lora_unmerged_primal_H100_eq_B200"])
                    and p2["multitenant_lora_4096x4096_r32_B2048"]["flips_B2048_vs_B1_solo"] == 0,
                }),
            ]),
            ("CSA2 (V4.1)", [
                ("FP4 +|CED", {
                    "stock": csa2_h["parity_40l_and_drift_controls"]["control_ignore_ced_cut"]["lp_flips"] == 0
                    and csa2_cc["stock_H100_decode_b1_vs_B200_rl_b4"]["lp_flips"] == 0,
                    "ours": bool(csa2_cc["csa2_40l_H100_srv_b1_eq_B200_rl_b4"])
                    and bool(csa2_cc["quant_fp4_main_kv_H100_eq_B200"])
                    and bool(csa2_cc["v41_full_dim_5120_S1024_H100_eq_B200"]),
                }),
                ("HSI|Ckpt", {
                    "stock": csa2_h["real_hw_drift_untaped_checkpoint_probe"]["untaped_dynamic_gather_checkpoint_crashes"] == "0/6",
                    "ours": csa2_h["real_hw_drift_untaped_checkpoint_probe"]["taped_dynamic_gather_checkpoint_crashes"] == "0/6"
                    and csa2_h["real_hw_drift_untaped_checkpoint_probe"]["taped_topk_and_hsi_flip_pct"] == 0.0,
                }),
            ]),
        ]

        stacks = (("stock", "Stock / Untaped"), ("ours", "Fleet-invariant"))
        cs, gap, ggap = 25, 6, 30
        col_w = 50
        label_w, score_w = 128, 104
        gws = [len(cols) * col_w - (col_w - cs) for _, cols in groups]
        total_w = label_w + sum(gws) + (len(groups) - 1) * ggap + score_w
        x_cells = (width_svg - total_w) / 2 + label_w

        parts = [
            f'<line x1="40" y1="{y0 - 16}" x2="{width_svg - 40}" y2="{y0 - 16}" stroke="#e5e5e5" stroke-width="1"/>',
            f'<text x="{width_svg / 2}" y="{y0 + 10}" font-size="15" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">'
            f'Bitwise match &amp; checkpoint safety across Part 2 architectures (H100 &amp; B200)</text>',
        ]
        hy, ty = y0 + 38, y0 + 82
        gx = x_cells
        starts = []
        for (gname, cols), gw in zip(groups, gws, strict=True):
            starts.append(gx)
            parts.append(f'<text x="{gx + gw/2:.1f}" y="{hy:.1f}" font-size="12.5" fill="{C_INK}" text-anchor="middle" font-family="{FONT}">{gname}</text>')
            parts.append(f'<line x1="{gx:.1f}" y1="{hy + 7:.1f}" x2="{gx + gw:.1f}" y2="{hy + 7:.1f}" stroke="#d8d8d8" stroke-width="1"/>')
            for c, (lab, _) in enumerate(cols):
                lines = lab.split("|")
                for i_l, line in enumerate(lines):
                    yl = ty - 12.5 * (len(lines) - 1 - i_l)
                    parts.append(f'<text x="{gx + c * col_w + cs/2:.1f}" y="{yl:.1f}" font-size="10.2" fill="{C_MUTED}" text-anchor="middle" font-family="{FONT}">{line}</text>')
            gx += gw + ggap

        for s_i, (st, name) in enumerate(stacks):
            ry = ty + 14 + s_i * (cs + gap)
            weight = ' font-weight="bold"' if st == "ours" else ""
            parts.append(f'<text x="{x_cells - 12:.1f}" y="{ry + cs/2 + 4.5:.1f}" font-size="12.5" fill="{C_INK}" text-anchor="end" font-family="{FONT}"{weight}>{name}</text>')
            exact = total = 0
            for (_, cols), x0_g in zip(groups, starts, strict=True):
                for c, (_, res) in enumerate(cols):
                    x = x0_g + c * col_w
                    if res[st] is None:
                        parts.append(f'<rect x="{x + 0.5:.1f}" y="{ry + 0.5:.1f}" width="{cs - 1}" height="{cs - 1}" rx="2" fill="none" stroke="{C_AXIS}" stroke-dasharray="2 2"/>')
                        continue
                    ok = bool(res[st])
                    total += 1
                    exact += ok
                    parts.append(f'<rect x="{x:.1f}" y="{ry:.1f}" width="{cs}" height="{cs}" rx="2" fill="{"#cfe0a0" if ok else "#f7b8b4"}"/>')
            col = C_OURS if exact == total else C_CROSS
            parts.append(f'<text x="{starts[-1] + gws[-1] + 16:.1f}" y="{ry + cs/2 + 4.5:.1f}" font-size="12.5" fill="{col}" font-family="{FONT}"{weight}>{exact} / {total} exact</text>')
        return "\n".join(parts)

    W, H = 1100, 700
    legend_entries = [
        (f'<line x1="0" y1="0" x2="25" y2="0" stroke="{C_STOCK}" stroke-width="2" stroke-dasharray="5 4"/>'
         f'<circle cx="12.5" cy="0" r="2.8" fill="#fff" stroke="{C_STOCK}" stroke-width="1.4"/>',
         "PyTorch chunked WY BF16 (67.1% decode flips)", False),
        (f'<line x1="0" y1="0" x2="25" y2="0" stroke="{C_OURS}" stroke-width="2.6"/>'
         f'<circle cx="12.5" cy="0" r="3.5" fill="{C_OURS}"/>',
         "Ours: Recurrent fwd + Tensor-Core WY bwd (0 flips, 64× state cut)", True),
        (f'<line x1="0" y1="0" x2="25" y2="0" stroke="{C_FIXED}" stroke-width="2.2"/>'
         f'<circle cx="12.5" cy="0" r="3.1" fill="{C_FIXED}"/>',
         "Naive KL = 0 (recurrent fwd + fused Triton sequential bwd)", False),
    ]
    h_svg, h_rows = gdn_panel("h100", "H100", 82, 164, 368, 238)
    b_svg, b_rows = gdn_panel("b200", "B200", 632, 164, 368, 238)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
        legend_2x2_svg(62, 956, 22, legend_entries),
        f'<text x="40" y="96" font-size="16" fill="{C_INK}" font-family="{FONT}">Gated DeltaNet · Fwd + Bwd Step</text>',
        '<line x1="550" y1="116" x2="550" y2="456" stroke="#ececec" stroke-width="1"/>',
        h_svg,
        b_svg,
        part2_parity_strip(492, W),
        "</svg>",
    ]
    write_dual_svg("fig10_part2_hybrid_and_parity.svg", "nondeterminism-fig-hybrid-parity.svg", svg)

    traces = []
    for idx, rows in enumerate((h_rows, b_rows)):
        sfx = "" if idx == 0 else "2"
        for key, name, col, dash, width in [
            ("stock", "Stock chunked WY BF16 (67.1% flips)", C_STOCK, "dash", 2.0),
            ("naive_kl0", "Naive KL = 0 (Triton sequential bwd)", C_FIXED, "solid", 2.2),
            ("ours", "Ours: Recurrent fwd + Tensor-Core WY bwd", C_OURS, "solid", 2.8),
        ]:
            traces.append({
                "x": [r["T"] for r in rows], "y": [r[key] for r in rows],
                "name": name, "legendgroup": key, "showlegend": idx == 0,
                "mode": "lines+markers", "line": {"color": col, "width": width, "dash": dash},
                "xaxis": f"x{sfx}", "yaxis": f"y{sfx}",
            })
    layout = {
        "font": {"family": FONT, "color": C_INK},
        "paper_bgcolor": "#fff", "plot_bgcolor": "#fff",
        "legend": {"orientation": "h", "x": 0.5, "xanchor": "center", "y": 1.15},
        "grid": {"rows": 1, "columns": 2, "pattern": "independent"},
        "xaxis": {"title": "Sequence length", "type": "log", "gridcolor": C_GRID},
        "yaxis": {"title": "H100 Fwd + Bwd (ms)", "gridcolor": C_GRID, "rangemode": "tozero"},
        "xaxis2": {"title": "Sequence length", "type": "log", "gridcolor": C_GRID},
        "yaxis2": {"title": "B200 Fwd + Bwd (ms)", "gridcolor": C_GRID, "rangemode": "tozero"},
        "margin": {"t": 75, "b": 55, "l": 65, "r": 25},
    }
    write_plotly_html(HTML_DIR / "fig10_part2_hybrid_and_parity.html", "Gated DeltaNet Dual-Factorization", "gdn_plot", traces, layout)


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

    strahler_data = load_json("probe_strahler_tp_sol.json")
    tbik_data = load_json("probe_tbik_comparison.json")
    mla_data = load_json("probe_mla_asymmetric_kl0.json")
    mla_bos_data = load_json("probe_mla_bos_fix.json")
    swa_data = load_json("probe_swa_twosweep_kl0.json")
    general_data = load_json("probe_general_applications.json")
    csa2_data = load_json("probe_csa2_kl0.json")

    generate_part2_strahler_tp_figure(strahler_data, tbik_data)
    generate_part2_mla_figure(mla_data, mla_bos_data)
    generate_part2_csa2_figure(csa2_data)
    generate_part2_swa_figure(swa_data)
    generate_part2_hybrid_and_parity_figure(
        general_data, strahler_data, mla_data, mla_bos_data, swa_data, tp_data, csa2_data
    )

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

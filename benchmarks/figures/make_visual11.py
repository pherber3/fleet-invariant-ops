#!/usr/bin/env python3
# ruff: noqa: RUF001
"""Generate assets/nondeterminism-visual-11.svg: the causal cone behind chunked sliding-window training.

Toy scale (6 layers, W = 4) so the cone fits; the captions carry the real 36-layer, W = 1,024, 32K numbers.
Grid: tokens left to right, layers bottom (input) to top. Each state (t, l) depends on (t - W + 1 .. t, l - 1),
so the first token of chunk c depends on inputs L(W - 1) tokens back. Three stacked panels share the axis:
  1. replay a W-token halo: recomputing from layer 0 inside the halo is exact only where a cell's own cone
     stays inside it; red spreads up and into chunk c (the 17.84% flipped logits);
  2. replay the whole cone: everything exact, but the recomputed trapezoid is large (+258%);
  3. save the boundary KV: the W - 1 tokens per layer right before the cut, kept from the forward
     sweep, so nothing is replayed.
Static, in the palette and type of visual-5 / 9 / 10.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "assets" / "fonts"))
from svg_font import FONT_STACK, embed  # noqa: E402

OUT = REPO / "assets" / "nondeterminism-visual-11.svg"

INK, MUTED, FAINT, GRID = "#393939", "#7a7a7a", "#b8b8b8", "#ececec"
OLIVE, RED, AMBER = "#5a850c", "#ef402c", "#d9890b"
F_CHUNK, F_WRONG, F_REDO, F_SAVED = "#eef3e3", "#f7b8b4", "#f6d9a8", "#b9cf8f"
F = FONT_STACK

L, WIN = 6, 4  # toy: layers above the input row, window width (self + 3 previous)
REACH = WIN - 1
T_LO, T_HI = -18, 5  # token columns shown (the cone reaches exactly 18 back); chunk c starts at token 0
HALO = WIN  # naive input halo width in tokens (W)
CONE = L * REACH  # 18 tokens back at the input row

W = 1100
GX, CW, CH, GAPX, GAPY = 258, 30, 12, 3, 3
PANEL_H = 150
TOP0 = 112
H = TOP0 + 3 * PANEL_H + 34


def gx(t: int) -> float:
    return GX + (t - T_LO) * (CW + GAPX)


def gy(top: float, layer: int) -> float:
    return top + (L - layer) * (CH + GAPY)


def text(px, py, s, size=13.0, fill=INK, anchor="middle", italic=False, weight=None):
    it = ' font-style="italic"' if italic else ""
    wt = f' font-weight="{weight}"' if weight else ""
    return (f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-family="{F}"{it}{wt}>{s}</text>')


def cell(t: int, layer: int, top: float, fill: str) -> str:
    return f'<rect x="{gx(t):.1f}" y="{gy(top, layer):.1f}" width="{CW}" height="{CH}" rx="1.5" fill="{fill}"/>'


def empty(t: int, layer: int, top: float) -> str:
    cx, cy = gx(t) + CW / 2, gy(top, layer) + CH / 2
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="1.3" fill="{FAINT}"/>'


def cone_outline(top: float, col: str = INK, opacity: float = 0.75) -> str:
    """Dependence cone of the first chunk token (t = 0, top layer): its left edge steps back REACH per layer."""
    xr = gx(0) + CW + 1.5
    x_cur = gx(0) - 1.5
    pts = [(x_cur, gy(top, L) + CH + 1.5)]
    for layer in range(L - 1, -1, -1):
        left = gx(-REACH * (L - layer)) - 1.5
        y_top = gy(top, layer) - 1.5
        pts += [(x_cur, y_top), (left, y_top)]  # down the previous edge, then step left at this layer's top
        x_cur = left
    pts += [(x_cur, gy(top, 0) + CH + 1.5), (xr, gy(top, 0) + CH + 1.5), (xr, gy(top, L) + CH + 1.5)]
    d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
    return (f'<path d="{d}" fill="none" stroke="{col}" stroke-width="1.2" stroke-dasharray="4 3" '
            f'stroke-linejoin="round" opacity="{opacity}"/>')


def query_ring(top: float) -> str:
    cx, cy = gx(0) + CW / 2, gy(top, L) + CH / 2
    return f'<rect x="{cx - CW / 2 - 3:.1f}" y="{cy - CH / 2 - 3:.1f}" width="{CW + 6}" height="{CH + 6}" ' \
           f'rx="3" fill="none" stroke="{INK}" stroke-width="1.6"/>'


def cut(top: float) -> str:
    x = gx(0) - GAPX / 2
    return (f'<line x1="{x:.1f}" y1="{gy(top, L) + CH + 5:.1f}" x2="{x:.1f}" y2="{gy(top, 0) + CH + 8:.1f}" '
            f'stroke="{INK}" stroke-width="1.2" stroke-dasharray="4 3"/>')


def band_label(top: float, s: str, col: str) -> str:
    return text(gx(0) - 10, gy(top, L) - 8, s, 12, col, anchor="end", italic=True)


def panel_text(top: float, title: str, sub: str, result: str, col: str, bold: bool = False) -> str:
    y = gy(top, L) + 8
    return (text(22, y, title, 15, anchor="start", weight="600" if bold else None)
            + text(22, y + 18, sub, 12, MUTED, anchor="start", italic=True)
            + text(22, y + 18 * 2 + 4, result, 13, col, anchor="start", weight="600"))


b: list[str] = [f'<rect width="{W}" height="{H}" fill="#fff"/>']

# ---- header and legend
b.append(text(22, 30, "Why a W-token halo is not enough: the causal cone", 17, anchor="start"))
b.append(text(22, 50, f"toy scale: {L} layers, W = {WIN} · each state reads its own position and the {REACH} before it,"
              " one layer down", 12.5, MUTED, anchor="start", italic=True))
legend = [
    (F_CHUNK, "chunk c, exact"),
    (F_REDO, "recomputed, exact"),
    (F_WRONG, "wrong: missing history"),
    (F_SAVED, "saved boundary KV"),
]
lx = 22.0
for fill, lab in legend:
    b.append(f'<rect x="{lx:.1f}" y="62" width="16" height="10" rx="1.5" fill="{fill}"/>')
    b.append(text(lx + 22, 71, lab, 12.5, anchor="start"))
    lx += 22 + len(lab) * 6.3 + 26
b.append(f'<path d="M{lx:.1f} 67 h22" stroke="{INK}" stroke-width="1.2" stroke-dasharray="4 3"/>')
b.append(text(lx + 28, 71, "what chunk c's first token depends on", 12.5, anchor="start"))

panels = [TOP0 + k * PANEL_H for k in range(3)]

# ---- Panel 1: replay a W-token halo (recompute from the input row inside the halo only)
top = panels[0]
b.append(panel_text(top, "Replay a W-token halo", "recompute layers from the halo's inputs",
                    "17.84% of logits flip · KL > 0", RED))
for layer in range(L + 1):
    for t in range(T_LO, T_HI + 1):
        if t < -HALO:
            b.append(empty(t, layer, top))
            continue
        exact = t - REACH * layer >= -HALO  # its own cone stays inside what was loaded
        if t < 0:
            b.append(cell(t, layer, top, F_REDO if exact else F_WRONG))
        else:
            b.append(cell(t, layer, top, F_CHUNK if exact else F_WRONG))
b.append(cone_outline(top))
b.append(query_ring(top))
b.append(cut(top))
b.append(band_label(top, f"halo: {HALO} tokens", AMBER))

# ---- Panel 2: replay the whole cone
top = panels[1]
b.append(panel_text(top, "Replay the whole cone", "recompute every state chunk c needs",
                    "+258% tokens · 4,951 ms", AMBER))
for layer in range(L + 1):
    need_from = -REACH * (L - layer)  # leftmost state at this layer that chunk c depends on
    for t in range(T_LO, T_HI + 1):
        if t >= 0:
            b.append(cell(t, layer, top, F_CHUNK))
        elif t >= need_from and layer < L:
            b.append(cell(t, layer, top, F_REDO))
        else:
            b.append(empty(t, layer, top))
b.append(cone_outline(top))
b.append(query_ring(top))
b.append(cut(top))
b.append(text(gx(-CONE) + CW / 2 - 6, gy(top, 0) + CH + 16, f"{CONE} tokens back = L(W − 1)", 12, AMBER,
              anchor="start", italic=True))

# ---- Panel 3: save the boundary KV (each layer's last W - 1 keys and values, kept from the forward sweep)
top = panels[2]
b.append(panel_text(top, "Save the boundary KV", "keep each layer's last W − 1 KV pairs",
                    "0 tokens replayed · 1,321 ms", OLIVE, bold=True))
for layer in range(L + 1):
    for t in range(T_LO, T_HI + 1):
        if t >= 0:
            b.append(cell(t, layer, top, F_CHUNK))
        elif t >= -REACH and layer < L:
            b.append(cell(t, layer, top, F_SAVED))
        else:
            b.append(empty(t, layer, top))
b.append(query_ring(top))
b.append(cut(top))
b.append(band_label(top, f"boundary: last {REACH} keys and values per layer", OLIVE))

# ---- shared token axis under the last panel, and a layer arrow on the right
ay = gy(panels[2], 0) + CH + 22
xc = gx(0) - GAPX / 2
b.append(text(xc - 8, ay, "← chunk c − 1", 12.5, MUTED, anchor="end", italic=True))
b.append(text(xc + 8, ay, "chunk c →", 12.5, INK, anchor="start", italic=True))
rx = gx(T_HI) + CW + 10
for p_i, top in enumerate(panels):
    y0, y1 = gy(top, 0) + CH, gy(top, L)
    b.append(f'<path d="M{rx:.1f} {y0 - 2:.1f} V{y1 + 3:.1f}" stroke="{FAINT}" stroke-width="1.1"/>')
    b.append(
        f'<path d="M{rx - 2.8:.1f} {y1 + 7.5:.1f} L{rx:.1f} {y1 + 2.0:.1f} L{rx + 2.8:.1f} {y1 + 7.5:.1f}" '
        f'fill="none" stroke="{FAINT}" stroke-width="1.1" stroke-linejoin="round" stroke-linecap="round"/>'
    )
    if p_i == 0:
        b.append(text(rx + 6, gy(top, L) + 9, f"L{L}", 10.8, MUTED, anchor="start", italic=True))
        b.append(text(rx + 6, gy(top, 0) + 10, "in", 10.8, MUTED, anchor="start", italic=True))
b.append(text(rx + 4, gy(panels[0], L) - 8, "layers", 11.2, MUTED, anchor="middle", italic=True))
b.append(text(W - 22, H - 12, "real run: 36 layers, W = 1,024, 32K tokens in 4K chunks, H100 step times", 12,
              MUTED, anchor="end", italic=True))

svg = embed(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">{"".join(b)}</svg>')
ET.fromstring(svg)
OUT.write_text(svg, encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes), H = {H}")

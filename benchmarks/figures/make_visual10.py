#!/usr/bin/env python3
# ruff: noqa: RUF001
"""Generate assets/nondeterminism-visual-10.svg: the two paged-SWA bugs, drawn as moved parentheses.

Panel A: one row of 16-token vLLM blocks (B0 = tokens 512-527, ...). Prefill groups them into 64-token
tiles from token 0, (B0 B1 B2 B3)(B4 B5 B6 B7); naive paged decode skips the freed B0 and groups
(B1 B2 B3 B4)(B5 B6 B7 B8). Same blocks, different groups, so online softmax rescales at different
places: Part 1's moved parentheses, one level up.
Panel B: anchoring at token 0 restores prefill's tile, which brings the freed B0 back. Its block_table
entry points at recycled physical block 0, so it must be masked at the load, not in the weights.
Static, in the palette and type of visual-5 / visual-9 / visual-10.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "assets" / "fonts"))
from svg_font import FONT_STACK, embed  # noqa: E402

OUT = REPO / "assets" / "nondeterminism-visual-10.svg"

W, H = 1100, 472
INK, MUTED, FAINT, GRID = "#393939", "#7a7a7a", "#b8b8b8", "#ececec"
ROUND, OLIVE, RED, EMPTY = "#f78427", "#5a850c", "#ef402c", "#eceef1"
LIVE_FILL, BAD_FILL = "#eef3e3", "#fdecea"
F = FONT_STACK

N_BLOCKS, CW, GAP = 9, 92, 4
CX0 = 186  # left edge of block B0


B0_ID = 32  # 512 // 16: the logical 16-token block that holds tokens 512..527
EDGE = 530  # first token inside the window (q = 1,041, W = 512)


def bx(i: float) -> float:
    """Left edge of block i (fractional i allowed)."""
    return CX0 + i * (CW + GAP)


def bcx(i: int) -> float:
    return bx(i) + CW / 2


def seam(i: int) -> float:
    """x of the seam just before block i (centre of the gap)."""
    return bx(i) - GAP / 2


def text(px, py, s, size=13.0, fill=INK, anchor="middle", italic=False, weight=None):
    it = ' font-style="italic"' if italic else ""
    wt = f' font-weight="{weight}"' if weight else ""
    return (f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-family="{F}"{it}{wt}>{s}</text>')


def sub(base: str, s: str, size: float = 10) -> str:
    return f'{base}<tspan baseline-shift="-3.5" font-size="{size}">{s}</tspan>'


def dot(px, py):
    return f'<circle cx="{px:.1f}" cy="{py}" r="5" fill="{ROUND}" stroke="#fff" stroke-width="1.5"/>'


def check(px, py, col=OLIVE):
    return (f'<path d="M{px - 5:.1f} {py:.1f} L{px - 1.5:.1f} {py + 3.5:.1f} L{px + 5:.1f} {py - 4:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>')


def cross(px, py, col=RED):
    a = 4
    return (f'<path d="M{px - a:.1f} {py - a:.1f} L{px + a:.1f} {py + a:.1f} M{px + a:.1f} {py - a:.1f} '
            f'L{px - a:.1f} {py + a:.1f}" fill="none" stroke="{col}" stroke-width="1.8" stroke-linecap="round"/>')


def bracket(i0: int, i1: int, y: float, col: str, up: bool, sw: float = 1.6) -> str:
    """Square bracket over blocks i0..i1-1, ticks pointing toward the row; orange dot where the tile closes."""
    xa, xb = bx(i0) + 9, bx(i1) - GAP - 9
    t = 9 if up else -9
    path = (f'<path d="M{xa:.1f} {y + t} V{y} H{xb:.1f} V{y + t}" fill="none" stroke="{col}" '
            f'stroke-width="{sw}" stroke-linejoin="round"/>')
    return path + dot(seam(i1), y)


def block(i: int, y: float, h: float = 40, freed: bool = False) -> str:
    if freed:
        cell = (f'<rect x="{bx(i):.1f}" y="{y}" width="{CW}" height="{h}" fill="{EMPTY}" stroke="{FAINT}" '
                f'stroke-width="1" stroke-dasharray="3 3"/>')
        return cell + text(bcx(i), y + 17, sub("B", str(B0_ID + i)), 14, MUTED, italic=True) + text(
            bcx(i), y + 32, "expired", 11, MUTED, italic=True)
    cell = f'<rect x="{bx(i):.1f}" y="{y}" width="{CW}" height="{h}" fill="{LIVE_FILL}"/>'
    return cell + text(bcx(i), y + 25, sub("B", str(B0_ID + i)), 14, INK, italic=True)


def tx(t: float) -> float:
    """x of token t inside the block row."""
    i, frac = divmod(t - 512, 16)
    return bx(i) + frac / 16 * CW


b: list[str] = [f'<rect width="{W}" height="{H}" fill="#fff"/>']

# ---- legend
b.append(dot(842, 30))
b.append(text(854, 34.5, "online softmax rescales here", 13.5, anchor="start"))

# ======================================================== Panel A
b.append(text(22, 36, "Same blocks, different parentheses", 17))
b[-1] = b[-1].replace('text-anchor="middle"', 'text-anchor="start"')
b.append(text(22, 56, "one cell = one 16-token vLLM block · one tile = 4 blocks, rescaled once at its end",
              13, MUTED, anchor="start", italic=True))

ROW_A = 146

# The sliding window: why the first block is gone (all 16 of its tokens are before 530).
WIN_Y = 80
RIGHT = bx(N_BLOCKS) - GAP
b.append(f'<path d="M{tx(EDGE):.1f} {WIN_Y + 7} V{WIN_Y} H{RIGHT - 2:.1f}" fill="none" stroke="{OLIVE}" '
         f'stroke-width="1.4" marker-end="url(#wa)"/>')
b.append(text(tx(EDGE) + 8, WIN_Y - 6, f"sliding window (q = 1,041, W = 512) starts at token {EDGE} →",
              12, OLIVE, anchor="start", italic=True))
b.append(text(tx(EDGE) - 8, WIN_Y + 4, "← expired", 12, MUTED, anchor="end", italic=True))

b.append(text(22, ROW_A - 26, "Training prefill", 15, anchor="start"))
b.append(text(22, ROW_A - 9, "tiles start at token 0", 12, MUTED, anchor="start", italic=True))
b.append(bracket(0, 4, ROW_A - 16, INK, up=True))
b.append(bracket(4, 8, ROW_A - 16, INK, up=True))

for i in range(N_BLOCKS):
    b.append(block(i, ROW_A, freed=(i == 0)))
    lo = 512 + 16 * i
    b.append(text(bcx(i), ROW_A + 58, f"{lo}–{lo + 15}", 11.5, MUTED))

NAIVE_Y = ROW_A + 76
b.append(bracket(1, 5, NAIVE_Y, RED, up=False))
b.append(bracket(5, 9, NAIVE_Y, RED, up=False))
b.append(text(22, NAIVE_Y + 6, "Paged decode, naive", 15, anchor="start"))
b.append(text(22, NAIVE_Y + 23, "freed " + sub("B", "32", 9) + ", so it starts at " + sub("B", "33", 9), 12, MUTED,
              anchor="start", italic=True))

# Seam guides: where each side rescales. They start clear of the orange dot and stop at the row.
for i, col, y0, y1 in ((4, INK, ROW_A - 9, ROW_A), (8, INK, ROW_A - 9, ROW_A),
                       (5, RED, ROW_A + 40, NAIVE_Y - 7), (9, RED, ROW_A + 40, NAIVE_Y - 7)):
    if i < N_BLOCKS:
        b.append(f'<line x1="{seam(i):.1f}" y1="{y0}" x2="{seam(i):.1f}" y2="{y1}" stroke="{col}" '
                 f'stroke-width="1" stroke-dasharray="2 3" opacity="0.6"/>')

CAP_A = NAIVE_Y + 34
b.append(cross(bx(1) + 6, CAP_A - 4))
b.append(text(bx(1) + 18, CAP_A, "same tokens, grouped one block later: every rescale moves, so the bits differ",
              13.5, RED, anchor="start"))
b.append(text(bx(N_BLOCKS) - GAP, CAP_A, "KL > 0", 13.5, RED, anchor="end", weight="600"))

# ======================================================== Panel B
DIV = CAP_A + 26
b.append(f'<line x1="22" y1="{DIV}" x2="{bx(N_BLOCKS) - GAP:.1f}" y2="{DIV}" stroke="{GRID}" stroke-width="1"/>')
TB = DIV + 34
b.append(text(22, TB, "Fix the parentheses, and " + sub("B", "32", 12) + " comes back", 17, anchor="start"))
b.append(text(22, TB + 20, "start tiles at token 0 again: the groups match prefill, but " + sub("B", "32", 9)
              + "’s memory was freed", 13, MUTED, anchor="start", italic=True))

ROW_B = TB + 72
b.append(text(22, ROW_B + 17, "Paged decode, ours", 15, anchor="start", weight="600"))
b.append(text(22, ROW_B + 34, "tiles start at token 0", 12, MUTED, anchor="start", italic=True))
b.append(bracket(0, 4, ROW_B - 16, OLIVE, up=True))
b.append(f'<rect x="{bx(0):.1f}" y="{ROW_B}" width="{CW}" height="40" fill="{BAD_FILL}" stroke="{RED}" '
         f'stroke-width="1.4"/>')
b.append(text(bcx(0), ROW_B + 17, sub("B", "32"), 14, RED, italic=True))
b.append(text(bcx(0), ROW_B + 32, "→ block 0", 11, RED, italic=True))
b.extend(block(i, ROW_B) for i in (1, 2, 3))
b.append(text(bcx(0), ROW_B + 58, "recycled · NaN?", 11.5, RED, italic=True))
b.extend(text(bcx(i), ROW_B + 58, "live", 11.5, OLIVE, italic=True) for i in (1, 2, 3))

# The two ways to drop B0 from tl.dot(p, v), to the right of the tile.
RX = bx(4) + 26
b.append(text(RX, ROW_B - 10, sub("B", "32") + "'s share of tl.dot(p, v)", 13, MUTED, anchor="start", italic=True))
b.append(cross(RX + 5, ROW_B + 13))
b.append(text(RX + 18, ROW_B + 17, "mask the weights:  p = 0, v = NaN  →  0 × NaN = NaN", 14, RED, anchor="start"))
b.append(check(RX + 5, ROW_B + 41))
b.append(text(RX + 18, ROW_B + 45, "mask the load:  v reads 0.0  →  the sum matches prefill", 14, OLIVE,
              anchor="start"))
b.append(text(bx(N_BLOCKS) - GAP, ROW_B + 45, "KL = 0", 13.5, OLIVE, anchor="end", weight="600"))

svg = embed(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}"><defs>'
            f'<marker id="wa" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0 0 L8 4 L0 8 z" fill="{OLIVE}"/></marker></defs>{"".join(b)}</svg>')
ET.fromstring(svg)
OUT.write_text(svg, encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")

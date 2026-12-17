#!/usr/bin/env python3
# ruff: noqa: RUF001
"""Generate assets/nondeterminism-visual-9.svg: the streaming Horton-Strahler stack over 8 slabs.

Pure-CSS animation in the style of Part 1's diagrams (visual-5/6/8): cumulative tree edges draw in
with a pathLength dash sweep, and the right panel swaps discrete snapshots of the live-tile stack.
Under prefers-reduced-motion it freezes on the most informative frame (after slab 6: slots 2, 1, 0 full).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "assets" / "fonts"))
from svg_font import FONT_STACK, embed  # noqa: E402

OUT = REPO / "assets" / "nondeterminism-visual-9.svg"
PREVIEW = int(sys.argv[1]) if len(sys.argv) > 1 else None  # render another frame as the static one
if PREVIEW is not None:
    OUT = Path(__file__).resolve().parent / "out" / f"v9_preview_{PREVIEW}.svg"

W, H = 1100, 600
INK, MUTED, FAINT, GRID = "#393939", "#7a7a7a", "#b8b8b8", "#ececec"
EDGE, ROUND, OLIVE, EMPTY = "#9a9a9a", "#f78427", "#5a850c", "#eceef1"
COLORS = ["#ef402c", "#f7a224", "#ffa8aa", "#824665", "#3b6ea5", "#8fc1e3", "#a9c47f", "#3f8f86"]
DARK = {0, 3, 4, 7}
N = 8
LOOP_S = 26
STATIC_STATE = 0  # filled in below: index of the frame shown under reduced motion
F = FONT_STACK


def sub(base: str, s: str, size: float = 9.5) -> str:
    return f'{base}<tspan baseline-shift="-3.5" font-size="{size}">{s}</tspan>'


def name(lo: int, hi: int) -> str:
    """Label for the partial sum over slabs lo..hi-1."""
    return sub("S", str(lo)) if hi - lo == 1 else sub("S", f"{lo}–{hi - 1}" if hi - lo > 2 else f"{lo}{hi - 1}")


def bin4(x: int) -> str:
    return sub(format(x, "04b"), "2", 9)


def ctz(x: int) -> int:
    return (x & -x).bit_length() - 1


def text(
    x: float,
    y: float,
    s: str,
    size: float = 13,
    fill: str = INK,
    anchor: str = "middle",
    italic: bool = False,
    weight: str | None = None,
    extra: str = "",
) -> str:
    it = ' font-style="italic"' if italic else ""
    wt = f' font-weight="{weight}"' if weight else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
        f'font-family="{F}"{it}{wt}{extra}>{s}</text>'
    )


def main() -> None:
    global STATIC_STATE
    states: list[dict] = []
    stack: list[tuple[int, int] | None] = [None, None, None]
    output: tuple[int, int] | None = None
    node_state: dict[tuple[int, int], int] = {}  # tree node -> state index at which it appears
    frame_span: dict[int, list[int]] = {}

    for s in range(N):
        m = ctz(s + 1)
        work = (s, s + 1)
        node_state[work] = len(states)
        frame_span[s] = [len(states)]
        merges_word = {0: "no merges", 1: "1 merge"}.get(m, f"{m} merges")
        states.append({
            "kind": "arrive",
            "stack": list(stack),
            "work": work,
            "output": output,
            "cap": f"slab {s} finishes · s + 1 = {bin4(s + 1)} · ctz = {m}, {merges_word}",
        })
        for k in range(m):
            left = stack[k]
            assert left is not None
            work = (left[0], work[1])
            stack[k] = None
            node_state[work] = len(states)
            states.append({
                "kind": "merge",
                "stack": list(stack),
                "work": work,
                "output": output,
                "cap": f"merge {k + 1} of {m}: slot {k} + working tile → {name(*work)}",
            })
        if s == N - 1:
            output = work
            cap = f"push {name(*work)} into slot 3 · slabs 8–15 build the other half"
        else:
            stack[m] = work
            cap = f"push {name(*work)} into slot {m}"
        states.append({"kind": "push", "stack": list(stack), "work": None, "output": output, "cap": cap})
        frame_span[s].append(len(states))
        if s == 6:
            STATIC_STATE = len(states) - 1
    if PREVIEW is not None:
        STATIC_STATE = PREVIEW

    dur = {"arrive": 3.0, "merge": 4.2, "push": 3.0}
    t = 2.5
    for st in states:
        st["a"] = t
        t += dur[st["kind"]]
        st["b"] = t
    end_hold = 95.0
    states[-1]["b"] = end_hold
    assert t < 85, t

    css: list[str] = []
    for i, st in enumerate(states):
        a, b = st["a"], st["b"]
        fade = 0.5
        if i == len(states) - 1:
            css.append(f"@keyframes w{i}{{0%,{a:.2f}%{{opacity:0}}{a + fade:.2f}%,{end_hold}%{{opacity:1}}100%{{opacity:0}}}}")
        else:
            css.append(
                f"@keyframes w{i}{{0%,{a:.2f}%{{opacity:0}}{a + fade:.2f}%,{b:.2f}%{{opacity:1}}"
                f"{b + fade:.2f}%,100%{{opacity:0}}}}"
            )
        css.append(f".w{i}{{animation:w{i} {LOOP_S}s linear infinite both}}")
        css.append(f"@keyframes a{i}{{0%,{a:.2f}%{{opacity:0}}{a + 1.2:.2f}%,{end_hold}%{{opacity:1}}100%{{opacity:0}}}}")
        css.append(f".a{i}{{animation:a{i} {LOOP_S}s ease-in-out infinite both}}")
        css.append(
            f"@keyframes k{i}{{0%,{a:.2f}%{{stroke-dasharray:1;stroke-dashoffset:1}}"
            f"{a + 1.6:.2f}%,{end_hold}%{{stroke-dasharray:1;stroke-dashoffset:0}}"
            f"100%{{stroke-dasharray:1;stroke-dashoffset:1}}}}"
        )
        css.append(f".k{i}{{animation:k{i} {LOOP_S}s ease-in-out infinite both}}")

    for s, (lo, hi) in frame_span.items():
        a, b = states[lo]["a"], states[hi - 1]["b"]
        css.append(
            f"@keyframes f{s}{{0%,{a:.2f}%{{opacity:0}}{a + 0.5:.2f}%,{b:.2f}%{{opacity:1}}"
            f"{b + 0.5:.2f}%,100%{{opacity:0}}}}"
        )
        css.append(f".f{s}{{animation:f{s} {LOOP_S}s linear infinite both}}")
    css.append("@media (prefers-reduced-motion:reduce){.mv{animation:none!important}}")

    def vis(i: int) -> str:
        return "opacity:1" if i <= STATIC_STATE else "opacity:0"

    def win(i: int) -> str:
        return "opacity:1" if i == STATIC_STATE else "opacity:0"

    defs: list[str] = []
    ranges = sorted(node_state)
    for lo, hi in ranges:
        if hi - lo == 1:
            continue
        stops = "".join(
            f'<stop offset="{j / (hi - lo - 1):.3f}" stop-color="{COLORS[lo + j]}"/>' for j in range(hi - lo)
        )
        defs.append(f'<linearGradient id="g{lo}{hi}" x1="0" x2="1" y1="0" y2="0">{stops}</linearGradient>')

    def fill_of(r: tuple[int, int]) -> str:
        lo, hi = r
        return COLORS[lo] if hi - lo == 1 else f"url(#g{lo}{hi})"

    body: list[str] = []
    leaf_y, level_dy, tile_sz = 470, 92, 40
    tree_cx = 325

    def leaf_x(i: int) -> float:
        return tree_cx - 3.5 * 70 + 70 * i

    def node_xy(lo: int, hi: int) -> tuple[float, float]:
        h = (hi - lo).bit_length() - 1
        return (sum(leaf_x(i) for i in range(lo, hi)) / (hi - lo), leaf_y - level_dy * h)

    body.append(text(tree_cx, 72, "The 16-slab butterfly tree, first 8 slabs", 18))
    body.append(
        text(tree_cx, 93, "slabs finish left to right; each + fires the moment both inputs exist", 13, MUTED, italic=True)
    )

    for lo, hi in ranges:
        if hi - lo == 1:
            continue
        px, py = node_xy(lo, hi)
        i = node_state[(lo, hi)]
        mid = (lo + hi) // 2
        for child in ((lo, mid), (mid, hi)):
            cx, cy = node_xy(*child)
            top = cy - tile_sz / 2 if child[1] - child[0] == 1 else cy - 9
            yb = py + 9
            ym = (top + yb) / 2
            base = (
                "stroke-dasharray:1;stroke-dashoffset:0"
                if i <= STATIC_STATE
                else "stroke-dasharray:1;stroke-dashoffset:1"
            )
            body.append(
                f'<path d="M{cx:.1f} {top:.1f} C{cx:.1f} {ym:.1f} {px:.1f} {ym:.1f} {px:.1f} {yb:.1f}" '
                f'fill="none" stroke="{EDGE}" stroke-width="1.3" pathLength="1" class="mv k{i}" style="{base}"/>'
            )

    for s in range(N):
        x = leaf_x(s)
        i = node_state[(s, s + 1)]
        body.append(
            f'<rect x="{x - tile_sz / 2:.1f}" y="{leaf_y - tile_sz / 2}" width="{tile_sz}" height="{tile_sz}" fill="{EMPTY}"/>'
        )
        tc = "#fff" if s in DARK else INK
        body.append(
            f'<g class="mv a{i}" style="{vis(i)}"><rect x="{x - tile_sz / 2:.1f}" y="{leaf_y - tile_sz / 2}" '
            f'width="{tile_sz}" height="{tile_sz}" fill="{COLORS[s]}"/>'
            + text(x, leaf_y + 5, sub("S", str(s)), 14, tc, italic=True)
            + "</g>"
        )

    for lo, hi in ranges:
        if hi - lo == 1:
            continue
        x, y = node_xy(lo, hi)
        i = node_state[(lo, hi)]
        body.append(
            f'<g class="mv a{i}" style="{vis(i)}">'
            f'<circle cx="{x:.1f}" cy="{y}" r="9" fill="#fff" stroke="{INK}" stroke-width="1.2"/>'
            f'<path d="M{x - 4.2:.1f} {y:.1f} H{x + 4.2:.1f} M{x:.1f} {y - 4.2:.1f} V{y + 4.2:.1f}" '
            f'stroke="{INK}" stroke-width="1.2" stroke-linecap="round" fill="none"/>'
            + f'<circle cx="{x + 11:.1f}" cy="{y - 9}" r="4" fill="{ROUND}"/>'
            + text(x - 14, y + 4.5, name(lo, hi), 13, MUTED, anchor="end", italic=True)
            + "</g>"
        )

    for s in range(N):
        x = leaf_x(s)
        lo, hi = frame_span[s]
        static = "opacity:1" if lo <= STATIC_STATE < hi else "opacity:0"
        body.append(
            f'<g class="mv f{s}" style="{static}">'
            f'<path d="M{x - 6:.1f} {leaf_y + 34} L{x:.1f} {leaf_y + 27} L{x + 6:.1f} {leaf_y + 34} z" fill="{OLIVE}"/>'
            + text(x, leaf_y + 50, f"slab {s}", 12, OLIVE, italic=True)
            + "</g>"
        )

    body.append(
        text(
            tree_cx,
            560,
            "(("
            + sub("S", "0")
            + " + "
            + sub("S", "1")
            + ") + ("
            + sub("S", "2")
            + " + "
            + sub("S", "3")
            + ")) + (("
            + sub("S", "4")
            + " + "
            + sub("S", "5")
            + ") + ("
            + sub("S", "6")
            + " + "
            + sub("S", "7")
            + "))",
            15,
            INK,
            italic=True,
        )
    )
    body.append(text(tree_cx, 582, "the same pairings at every TP degree", 13, MUTED, italic=True))
    body.append(f'<line x1="652" y1="60" x2="652" y2="580" stroke="{GRID}" stroke-width="1"/>')

    pcx = 876
    body.append(text(pcx, 72, "Live tiles", 18))
    body.append(
        text(
            pcx,
            93,
            "slot k holds one finished subtree of 2" + '<tspan dy="-5" font-size="9.5">k</tspan><tspan dy="5"> slabs</tspan>',
            13,
            MUTED,
            italic=True,
        )
    )

    box_w, box_h = 80, 58
    work_x, work_y = pcx - box_w / 2, 140
    slot_y = 262
    slot_x = [pcx - 184 + j * 96 for j in range(4)]
    slot_label = ["slot 3", "slot 2", "slot 1", "slot 0"]
    slot_size = ["8 slabs", "4 slabs", "2 slabs", "1 slab"]

    body.append(text(pcx, work_y - 10, "working tile", 13, INK))
    body.append(
        f'<rect x="{work_x:.1f}" y="{work_y}" width="{box_w}" height="{box_h}" rx="3" fill="none" '
        f'stroke="{FAINT}" stroke-width="1" stroke-dasharray="3 3"/>'
    )
    for j in range(4):
        x = slot_x[j]
        body.append(text(x + box_w / 2, slot_y - 10, slot_label[j], 13, INK))
        body.append(
            f'<rect x="{x:.1f}" y="{slot_y}" width="{box_w}" height="{box_h}" rx="3" fill="none" '
            f'stroke="{FAINT}" stroke-width="1" stroke-dasharray="3 3"/>'
        )
        body.append(text(x + box_w / 2, slot_y + box_h + 17, slot_size[j], 12, MUTED, italic=True))
    body.append(text(pcx, 404, "occupied slots, read as a binary number = slabs folded so far", 12.5, MUTED, italic=True))

    def tile(x: float, y: float, r: tuple[int, int]) -> str:
        return (
            f'<rect x="{x + 8:.1f}" y="{y + 9}" width="{box_w - 16}" height="20" fill="{fill_of(r)}"/>'
            + text(x + box_w / 2, y + 48, name(*r), 14, INK, italic=True)
        )

    for i, st in enumerate(states):
        g = [f'<g class="mv w{i}" style="{win(i)}">']
        if st["work"] is not None:
            g.append(tile(work_x, work_y, st["work"]))
        occupancy = [st["output"] is not None] + [st["stack"][k] is not None for k in (2, 1, 0)]
        contents = [st["output"], st["stack"][2], st["stack"][1], st["stack"][0]]
        for j in range(4):
            if contents[j] is not None:
                g.append(tile(slot_x[j], slot_y, contents[j]))
            bit = "1" if occupancy[j] else "0"
            g.append(
                text(
                    slot_x[j] + box_w / 2,
                    378,
                    bit,
                    26,
                    OLIVE if occupancy[j] else FAINT,
                    weight="600" if occupancy[j] else None,
                )
            )
        live = sum(x is not None for x in st["stack"]) + (st["work"] is not None) + (st["output"] is not None)
        word = "tile" if live == 1 else "tiles"
        g.append(text(pcx, 460, f'<tspan fill="{OLIVE}" font-weight="600">{live}</tspan> {word} live', 20, INK))
        g.append(text(pcx, 490, st["cap"], 14, MUTED, italic=True))
        g.append("</g>")
        body.append("".join(g))

    body.append(text(pcx, 548, "Each + is a carry: ctz(s + 1) merges fire after slab s,", 13, MUTED, italic=True))
    body.append(text(pcx, 568, "and after the carries, occupied slots match the 1-bits of s + 1.", 13, MUTED, italic=True))

    legend = (
        f'<circle cx="842" cy="30" r="8" fill="#fff" stroke="{INK}" stroke-width="1.2"/>'
        f'<path d="M838.2 30.0 H845.8 M842.0 26.2 V33.8" stroke="{INK}" stroke-width="1.2" stroke-linecap="round" fill="none"/>'
        + text(856, 35, "fp32 add", 14, INK, anchor="start")
        + f'<circle cx="946" cy="30" r="4.5" fill="{ROUND}"/>'
        + text(956, 35, "rounds to a float", 14, INK, anchor="start")
    )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">'
        f'<style>{"".join(css)}</style><defs>{"".join(defs)}</defs>'
        f'<rect width="{W}" height="{H}" fill="#fff"/>{legend}{"".join(body)}</svg>'
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(embed(svg), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes), {len(states)} states, static frame = state {STATIC_STATE}")


if __name__ == "__main__":
    main()

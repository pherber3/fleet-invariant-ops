#!/usr/bin/env python3
"""Export static, print-safe vector PDFs from assets/nondeterminism-visual-*.svg
with enlarged, high-contrast typography and collision-free spacing for two-column
ICML / arXiv PDF rendering.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PAPER_DIR.parent / "assets"
FIG_DIR = PAPER_DIR / "figures"
DIAGRAM_INDICES = (2, 4, 5, 6, 7, 8)

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


def find_inkscape() -> str:
    env_path = os.environ.get("PATH", "")
    scoop_ink = Path.home() / "scoop" / "apps" / "inkscape" / "current" / "bin"
    if scoop_ink.exists():
        env_path = str(scoop_ink) + os.pathsep + env_path
    exe = shutil.which("inkscape", path=env_path)
    if not exe:
        raise FileNotFoundError("inkscape not found on PATH or in ~/scoop/apps/inkscape")
    return exe


def scale_font_size(fs: float) -> float:
    if fs <= 12.5:
        return round(fs * 1.44, 1)
    if fs <= 15.0:
        return round(fs * 1.36, 1)
    if fs <= 19.0:
        return round(fs * 1.24, 1)
    return round(fs * 1.10, 1)


def sanitize_raw_svg(svg_text: str, idx: int) -> str:
    # Strip embedded WOFF2 @font-face and CSS @keyframes animation blocks
    cleaned = re.sub(r"<style[^>]*>.*?</style>", "", svg_text, flags=re.S)
    # Strip outer full-canvas white background rect so --export-area-drawing crops tightly
    cleaned = re.sub(
        r'<rect\s+width="(?:1040|1100|1180)"\s+height="\d+"\s+fill="#fff"\s*/>',
        "",
        cleaned,
    )
    cleaned = cleaned.replace("'Newsreader',Georgia,serif", "'Times New Roman',Times,serif")
    cleaned = cleaned.replace("Newsreader", "Times New Roman")
    cleaned = cleaned.replace(
        "ui-monospace,'SF Mono',Menlo,Consolas,monospace",
        "'Consolas','DejaVu Sans Mono',monospace",
    )
    cleaned = cleaned.replace(
        "ui-monospace,'SFMono-Regular',Menlo,Consolas,monospace",
        "'Consolas','DejaVu Sans Mono',monospace",
    )

    if idx == 6:
        # Replace tiny stacked K/2 fractions in TP=2 row with clean inline K/2 labels
        cleaned = re.sub(
            r'<text x="173\.0" y="400"[^>]*>0 …</text>'
            r'<text x="183\.0" y="392\.9878"[^>]*>K</text>'
            r'<path d="M178\.2498[^"]*"[^>]*/>'
            r'<text x="183\.0" y="407\.0122"[^>]*>2</text>',
            '<text x="174.0" y="401.5" font-size="12.5" fill="#fff" text-anchor="middle" '
            'font-family="\'Times New Roman\',Times,serif">0 … <tspan font-style="italic">K</tspan>/2</text>',
            cleaned,
        )
        cleaned = re.sub(
            r'<text x="271\.0" y="392\.9878"[^>]*>K</text>'
            r'<path d="M266\.2498[^"]*"[^>]*/>'
            r'<text x="271\.0" y="407\.0122"[^>]*>2</text>'
            r'<text x="281\.0" y="400"[^>]*>… <tspan font-style="italic">K</tspan></text>',
            '<text x="286.0" y="401.5" font-size="12.5" fill="#fff" text-anchor="middle" '
            'font-family="\'Times New Roman\',Times,serif"><tspan font-style="italic">K</tspan>/2 … <tspan font-style="italic">K</tspan></text>',
            cleaned,
        )
        cleaned = re.sub(
            r'<text x="394\.0672"[^>]*>\[0 …</text>.*?'
            r'<text x="475\.5428"[^>]*>… <tspan font-style="italic">K</tspan>\]</text>',
            '<text x="450.0" y="401" font-size="13.5" fill="#ea3b40" text-anchor="middle" '
            'font-family="\'Times New Roman\',Times,serif">[0 … <tspan font-style="italic">K</tspan>/2] + [<tspan font-style="italic">K</tspan>/2 … <tspan font-style="italic">K</tspan>]</text>',
            cleaned,
            flags=re.S,
        )

    if idx == 2:
        # Compact the empty middle vertical gap between top and bottom panels
        divider = '<path d="M40 318 H1140" fill="none" stroke="#e5e5e5" stroke-width="1"/>'
        if divider in cleaned:
            head, tail = cleaned.split(divider, 1)
            tail = tail[:-6]  # strip trailing </svg>
            cleaned = (
                head
                + '<path d="M40 292 H1140" fill="none" stroke="#e5e5e5" stroke-width="1"/>'
                + '<g transform="translate(0, -34)">'
                + tail
                + "</g></svg>"
            )

    return cleaned


def full_text(elem: ET.Element) -> str:
    return "".join(elem.itertext()).strip()


def enhance_dom(svg_text: str, idx: int) -> str:
    root = ET.fromstring(svg_text)

    # Darken low-contrast grays across all elements
    color_map = {
        "#7a7a7a": "#454545",
        "#a3a7ad": "#5a6069",
        "#b0b0b0": "#666666",
        "#b8b8b8": "#666666",
    }

    for elem in root.iter():
        fill = elem.get("fill")
        if fill in color_map:
            elem.set("fill", color_map[fill])

        tag = elem.tag.split("}")[-1]
        if tag == "rect" and idx == 2 and elem.get("x") == "984":
            # Spread bottom-right 3-item legend squares vertically to match larger text
            y = float(elem.get("y", "0"))
            if abs(y - 579) < 1:
                elem.set("y", "580")
            elif abs(y - 603) < 1:
                elem.set("y", "610")
            elif abs(y - 627) < 1:
                elem.set("y", "640")

        if tag == "rect" and idx == 8 and elem.get("y") == "637":
            # Spread bottom legend squares horizontally in visual-8
            x = float(elem.get("x", "0"))
            if abs(x - 385) < 1:
                elem.set("x", "355")
            elif abs(x - 625) < 1:
                elem.set("x", "655")

        if tag in ("circle", "text") and idx == 6:
            # Spread top legend horizontally in visual-6
            cy = elem.get("cy") or elem.get("y")
            if cy and float(cy) <= 36:
                attr = "cx" if "cx" in elem.attrib else "x"
                xv = float(elem.get(attr, "0"))
                if xv < 450:
                    elem.set(attr, f"{xv - 38:.1f}")
                elif xv > 650:
                    elem.set(attr, f"{xv + 38:.1f}")

        if tag in ("circle", "text") and idx == 7:
            # Spread 4-item top legend horizontally in visual-7
            cy = elem.get("cy") or elem.get("y")
            if cy and float(cy) <= 36:
                attr = "cx" if "cx" in elem.attrib else "x"
                xv = float(elem.get(attr, "0"))
                if xv < 350:
                    elem.set(attr, f"{xv - 54:.1f}")
                elif xv < 520:
                    elem.set(attr, f"{xv - 18:.1f}")
                elif xv < 700:
                    elem.set(attr, f"{xv + 22:.1f}")
                else:
                    elem.set(attr, f"{xv + 64:.1f}")

        if tag != "text":
            continue

        txt = full_text(elem)
        fs_str = elem.get("font-size")
        if not fs_str:
            continue
        fs = float(fs_str)
        x = float(elem.get("x", "0"))
        y = float(elem.get("y", "0"))

        # Keep single-letter labels inside tiny 14px boxes (visual-4 hardware atom) compact
        tiny_atom_box = idx == 4 and fs <= 10.5 and txt in {"a", "b", "c", "d"}
        # Keep "+" inside small 16px circle nodes or digits inside 28-32px cells cleanly fitted
        small_node = (
            (txt == "+" and fs <= 13.5)
            or (idx in (5, 6, 7) and txt in {"C₀", "C₁", "C₂", "C₃"} and fs <= 13.5)
            or (idx in (6, 7) and txt.startswith("GPU "))
        )

        if tiny_atom_box:
            new_fs = 11.5
        elif small_node:
            new_fs = round(fs * 1.24, 1)
        elif idx == 2 and txt in {"(b+a)", "(d+c)", "(c+d)", "(a+b)"} and fs <= 13.0:
            # Under narrow 44px XOR sub-columns in visual-2
            new_fs = 15.2
        else:
            new_fs = scale_font_size(fs)

        elem.set("font-size", f"{new_fs}")

        #Targeted anti-collision coordinate nudges
        if idx == 2:
            if txt == "reg":
                elem.set("x", f"{x - 5.5:.1f}")
                elem.set("y", f"{y - 3.0:.1f}")
            elif txt == "lane":
                elem.set("x", f"{x + 6.5:.1f}")
                elem.set("y", f"{y - 3.0:.1f}")
            elif txt in {"last bit", "first bit", "Reg 0", "Reg 1", "4 warps"}:
                elem.set("x", f"{x - 5.0:.1f}")
            elif txt == "32 lanes":
                elem.set("y", f"{y - 3.0:.1f}")
            elif txt in {"Identity", "XOR offset", "1 above diagonal", "1 below diagonal", "At kernel scale"}:
                elem.set("y", f"{y - 5.0:.1f}")
            elif txt in {"Reg", "Lane", "Warp"} and elem.get("text-anchor") == "end":
                elem.set("x", f"{x - 4.0:.1f}")
            elif txt in {"Reg", "Lane", "Warp"} and elem.get("text-anchor") == "middle":
                elem.set("y", f"{y - 3.0:.1f}")
            elif txt == "pairs survive":
                elem.set("y", "593")
            elif txt == "pairs cross":
                elem.set("y", "623")
            elif txt == "reorders within a level":
                elem.set("y", "653")
            elif txt in {"L0", "L1", "XOR 01", "XOR 10"}:
                elem.set("y", f"{y - 2.0:.1f}")

        elif idx == 5:
            if txt.startswith("SM "):
                elem.set("x", f"{x - 10.0:.1f}")
            elif txt == "epilogue":
                elem.set("x", f"{x + 4.0:.1f}")

        elif idx == 6:
            if txt.startswith("TP ="):
                elem.set("x", f"{x - 14.0:.1f}")
            elif txt.startswith("GPU "):
                elem.set("y", f"{y + 3.5:.1f}")
            elif txt in {"local chain", "one loop per GPU, then across", "ring order"}:
                elem.set("y", f"{y + 4.0:.1f}")

        elif idx == 7:
            if txt.startswith("GPU "):
                elem.set("y", f"{y + 3.5:.1f}")
            elif txt.startswith("Node "):
                elem.set("y", f"{y + 3.0:.1f}")

        elif idx == 8:
            if txt == "fixed 1":
                elem.set("x", "375.0")
            elif txt == "must be 0":
                elem.set("x", "675.0")
            elif txt in {"within block", "block"} and elem.get("text-anchor") == "middle":
                elem.set("y", f"{y + 4.0:.1f}")
            elif txt in {"within block", "block"} and elem.get("text-anchor") == "start":
                elem.set("x", f"{x + 4.0:.1f}")

    return ET.tostring(root, encoding="unicode")


def export_all() -> None:
    inkscape = find_inkscape()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        staged_svgs: list[str] = []
        for idx in DIAGRAM_INDICES:
            src = ASSETS_DIR / f"nondeterminism-visual-{idx}.svg"
            raw = sanitize_raw_svg(src.read_text(encoding="utf-8"), idx)
            enhanced = enhance_dom(raw, idx)
            cleaned_svg = tmp / src.name
            cleaned_svg.write_text(enhanced, encoding="utf-8")
            staged_svgs.append(str(cleaned_svg))
        subprocess.run(
            [
                inkscape,
                "--export-type=pdf",
                "--export-area-drawing",
                *staged_svgs,
            ],
            check=True,
        )
        for idx in DIAGRAM_INDICES:
            out_pdf = FIG_DIR / f"nondeterminism-visual-{idx}.pdf"
            shutil.copy2(tmp / out_pdf.name, out_pdf)
            print(f"Exported {out_pdf.name} ({out_pdf.stat().st_size} bytes)")


if __name__ == "__main__":
    export_all()

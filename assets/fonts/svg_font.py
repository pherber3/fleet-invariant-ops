#!/usr/bin/env python3
"""Embed the figure font (Newsreader) into SVGs so they render the same everywhere.

An SVG shown through <img> (the README, the write-up) cannot load fonts from outside the file,
so the font travels inside it as a base64 @font-face. Standard library only.

    python assets/fonts/svg_font.py assets/*.svg      # rewrite files in place
    from svg_font import embed; svg_text = embed(svg_text)

The Newsreader-figure*.woff2 files are subsets of Newsreader (opsz pinned to 10, weights 400-600,
Latin plus the symbols the figures use); see OFL.txt for the font's license.
"""

from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILY = "Newsreader"
FONT_STACK = "'Newsreader',Georgia,serif"
_OLD_STACK = re.compile(r"'Iowan Old Style BT','Iowan Old Style','Palatino Linotype',Georgia,serif")
_STYLE = re.compile(r'<style id="embedded-font">.*?</style>', re.S)
_SVG_OPEN = re.compile(r"<svg\b[^>]*>")


def _face(file: str, style: str) -> str:
    data = base64.b64encode((HERE / file).read_bytes()).decode("ascii")
    return (
        f"@font-face{{font-family:'{FAMILY}';font-style:{style};font-weight:400 600;"
        f"src:url(data:font/woff2;base64,{data}) format('woff2')}}"
    )


def embed(svg: str) -> str:
    """Point the serif text at Newsreader and (re)embed only the font styles the SVG uses."""
    svg = _OLD_STACK.sub(FONT_STACK, svg)
    svg = _STYLE.sub("", svg)
    if FAMILY not in svg:
        return svg
    faces = [_face("Newsreader-figure.woff2", "normal")]
    if 'font-style="italic"' in svg or "font-style:italic" in svg:
        faces.append(_face("Newsreader-figure-italic.woff2", "italic"))
    style = f'<style id="embedded-font">{"".join(faces)}</style>'
    match = _SVG_OPEN.search(svg)
    if match is None:
        raise ValueError("no <svg> root element")
    return svg[: match.end()] + style + svg[match.end() :]


if __name__ == "__main__":
    for name in sys.argv[1:]:
        path = Path(name)
        path.write_text(embed(path.read_text(encoding="utf-8")), encoding="utf-8")
        print(f"embedded font: {path}")

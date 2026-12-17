# /// script
# requires-python = ">=3.10"
# dependencies = ["markdown-it-py>=3", "mdit-py-plugins>=0.4"]
# ///
"""Build index.html from the post's Obsidian markdown.

    uv run build.py

Handles the Obsidian-specific pieces of the draft: `![[file.svg|width]]`
embeds (with a following `**Figure (...).**` line as the caption), `[^n]`
footnotes (rendered as margin notes), `$...$` / `$$...$$` math (typeset by
KaTeX in the browser), and the author/repo lines at the top.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import re
from pathlib import Path

from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "Deterministic LLMs, From a Register to a Fleet.md"
OUT = HERE / "index.html"
TEMPLATE = HERE / "template.html"
ASSETS = HERE.parent / "assets"  # figures are shared with the README
PAGE_URL = "https://pherber3.github.io/fleet-invariant-ops/writeup/"  # where the post is hosted (GitHub Pages)

ALT = {
    "nondeterminism-visual-2.svg": "Layout matrix over register, lane, and warp bits: the diagonal and upper triangle may hold ones, everything below the diagonal must be zero.",
    "nondeterminism-visual-4.svg": "Chains, trees, and hardware atoms compared by which reorderings of their inputs keep the bits identical.",
    "nondeterminism-visual-5.svg": "Fixed K chunks: prefill walks the chunks in order on one SM, decode computes them on separate SMs and adds the partial sums from chunk 0 upward.",
    "nondeterminism-visual-6.svg": "One fixed binary reduction tree over four chunks; with more GPUs, more of its additions cross NVLink.",
    "nondeterminism-visual-7.svg": "The same reduction tree on one GPU, one node of four GPUs, and two nodes of two GPUs; only the top addition crosses the network.",
    "nondeterminism-visual-8.svg": "An NVFP4 atom of 64 elements in four scale blocks, with which moves keep the bits and the ladder of allowed matrices from chain to unscaled atom.",
    "nondeterminism-visual-9.svg": "The first 8 slabs of the 16-slab butterfly tree folding left to right, beside a stack of live tiles whose occupied slots read as the binary count of slabs folded so far.",
    "nondeterminism-visual-10.svg": "Decode at q = 1,041 with W = 512 across 16-token vLLM blocks B32 through B40: prefill groups four blocks from token 0 (B32..B35, B36..B39), naive paged decode starts at B33 and shifts every online-softmax rescaling step by one block, and our token-0 paged decode masks tl.load on freed B32 (physical block 0) to 0.0 so tl.dot(p, v) avoids 0 * NaN.",
    "nondeterminism-visual-11.svg": "Toy 6-layer, W = 4 causal cone across a sequence chunk boundary: replaying only a W-token input halo leaves upper layers missing older history and bleeds errors into chunk c; replaying the full 18-token cone from input is exact at +258% extra tokens; saving each layer's final W - 1 boundary KV pairs across the cut keeps chunk c exact with 0 replayed tokens.",
    "nondeterminism-fig-gemm.svg": "BF16 GEMM throughput and bit flips across batch sizes on H100 and B200 for cuBLAS, fixed tiles, and fleet-invariant kernels.",
    "nondeterminism-fig-tp.svg": "AllReduce latency on 2 and 4 H100s for NCCL and the fixed butterfly, with a parity strip across TP sizes and batch sizes.",
    "nondeterminism-fig-5d.svg": "Bitwise parity against one GPU for DP, PP, CP, TP, and EP on 1x2, 1x4, and 2x2 H100 layouts.",
    "nondeterminism-fig-models.svg": "Parity grid for Qwen3-8B, Inkling-2-Mini, and Qwen3.5-9B: batch invariance on H100 and B200, H100 equals B200, and decode equals prefill.",
    "nondeterminism-fig-rlvr.svg": "Cross-fleet RLVR over 300 steps: share of flipped tokens per arm and reward curves.",
    "nondeterminism-fig-strahler-tp.svg": "Deterministic GEMM throughput across batch sizes on H100 and B200 comparing stock cuBLAS, our same-TP-degree kernel, our cross-TP Horton-Strahler 16-slab CUDA kernel, TBIK, and naive KL = 0 Triton TP.",
    "nondeterminism-fig-mla.svg": "DeepSeek-V3 MLA 32K absorbed decode latency and checkpointed single-layer training step latency on H100 and B200 comparing stock uncompressed MLA, naive KL = 0 symmetric absorbed MLA, and zero-cache asymmetric CUDA MLA.",
    "nondeterminism-fig-csa2.svg": "DeepSeek-V4.1-Flash CSA2 checkpointed training step latency on H100 and B200 for the full-dimension 4K block and the 40-layer CED RL step across single-pass stock checkpointing, veRL-style stock training, naive KL = 0 symmetric deterministic training, and asymmetric taped CSA2.",
    "nondeterminism-fig-swa.svg": "32K 36-layer sliding-window training step latency on H100 and B200 comparing stock unchunked training, broken R = W chunked replay, naive KL = 0 causal-cone replay, and Two-Sweep boundary-slice training.",
    "nondeterminism-fig-hybrid-parity.svg": "Gated DeltaNet forward-plus-backward step latency on H100 and B200 alongside a five-group Part 2 bitwise parity and checkpoint-safety matrix including CSA2.",
}

EMBED = re.compile(r"^!\[\[([^|\]]+)(?:\|(\d+))?\]\]\s*$")
CAPTION = re.compile(r"^\*\*Figure\b")
FOOTDEF = re.compile(r"^\[\^([^\]]+)\]:\s*(.*)$")
EPIGRAPH = re.compile(r'^\*(".+")\*(?:\s*(?:—|--|-)\s*(.+))?\s*$')


def slugify(text: str) -> str:
    text = re.sub(r"[`*_$\\'’]", "", text).lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def make_md() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": True, "typographer": True})
    md.enable(["table", "strikethrough", "smartquotes"])  # curly quotes only; no other replacements

    def math(content: str, options: dict) -> str:
        display = options.get("display_mode", False)
        tag = "div" if display else "span"
        cls = "tex tex-display" if display else "tex"
        return f'<{tag} class="{cls}">{html.escape(content.strip())}</{tag}>'

    dollarmath_plugin(md, allow_space=True, allow_digits=False, double_inline=True, renderer=math)
    return md


def build(source: Path = SOURCE, out: Path = OUT) -> None:
    md = make_md()
    lines = source.read_text(encoding="utf-8").splitlines()

    # Byline: "*Name*" then one or more "[label](url)" lines before the first heading.
    author = ""
    byline_links: list[tuple[str, str]] = []
    while lines and not lines[0].startswith("#"):
        line = lines.pop(0).strip()
        if m := re.fullmatch(r"\*(.+)\*", line):
            author = m.group(1)
        elif m := re.fullmatch(r"\[([^\]]*)\]\((.+)\)", line):
            byline_links.append((m.group(1), m.group(2)))

    notes: dict[str, str] = {}
    body: list[str] = []
    blocks: dict[str, str] = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip() == "---":  # section rules: headings already separate sections
            i += 1
            continue
        if m := FOOTDEF.match(line):
            notes[m.group(1)] = m.group(2)
            i += 1
            continue
        if line.strip() == "# Intro":
            i += 1
            continue
        if m := EPIGRAPH.match(line):
            key = f"@@BLOCK{len(blocks)}@@"
            cite = f"<cite>— {md.renderInline(m.group(2).strip())}</cite>" if m.group(2) else ""
            blocks[key] = f'<blockquote class="epigraph"><p>{md.renderInline(m.group(1))}</p>{cite}</blockquote>'
            body.append(key)
            i += 1
            continue
        if m := EMBED.match(line):
            name, width = m.group(1), m.group(2)
            caption = ""
            if i + 1 < len(lines) and CAPTION.match(lines[i + 1]):
                caption = lines[i + 1]
                i += 1
            svg_path = ASSETS / name
            if not svg_path.is_file():
                raise SystemExit(f"figure not found in {ASSETS}: {name}")
            native = re.search(r'<svg\b[^>]*?\sviewBox="[\d.\s-]+?\s([\d.]+)\s[\d.]+"', svg_path.read_text(encoding="utf-8"))
            native_attr = f' data-native-width="{native.group(1)}"' if native else ""
            src = html.escape(f"../assets/{name}")
            width_attr = f' width="{width}"' if width else ""
            alt = html.escape(ALT.get(name, ""), quote=True)
            fig = (
                f'<figure><a class="fig-link" href="{src}" title="Zoom in">'
                f'<img src="{src}"{width_attr}{native_attr} alt="{alt}" loading="lazy" decoding="async"></a>'
            )
            if caption:
                fig += f"<figcaption>{md.renderInline(caption)}</figcaption>"
            fig += "</figure>"
            key = f"@@BLOCK{len(blocks)}@@"
            blocks[key] = fig
            body.append(key)
            i += 1
            continue
        if line.startswith("#"):
            line = "#" + line  # the post title is the only <h1>
        body.append(line)
        i += 1

    # Footnotes become margin notes, numbered in order of first reference.
    order: list[str] = []
    dups: list[str] = []

    def ref(m: re.Match) -> str:
        label = m.group(1)
        if label in order:
            dups.append(label)
        else:
            order.append(label)
        return f"@@NOTE{order.index(label) + 1}@@"

    text = re.sub(r"\[\^([^\]]+)\]", ref, "\n".join(body))
    if dups:
        raise SystemExit(f"footnotes referenced more than once (duplicates margin box): {dups}")
    missing = [label for label in order if label not in notes]
    if missing:
        raise SystemExit(f"footnotes referenced but not defined: {missing}")

    env: dict = {}
    tokens = md.parse(text, env)
    toc: list[tuple[int, str, str]] = [(2, "intro", "Introduction")]
    used: set[str] = {"intro"}
    for idx, tok in enumerate(tokens):
        if tok.type == "heading_open":
            inline = tokens[idx + 1]
            title = inline.content
            slug = base = slugify(title)
            n = 2
            while slug in used:
                slug, n = f"{base}-{n}", n + 1
            used.add(slug)
            tok.attrSet("id", slug)
            toc.append((int(tok.tag[1]), slug, md.renderInline(title)))
    article = md.renderer.render(tokens, md.options, env)
    # Keep punctuation on the same line as the inline formula before it.
    article = re.sub(
        r'(<span class="math inline"><span class="tex">[^<]*</span></span>)([,.;:)])',
        r'<span class="nobr">\1\2</span>',
        article,
    )

    for key, block in blocks.items():
        article = article.replace(f"<p>{key}</p>", block)
    article = re.sub(
        r"<pre><code[^>]*>(.*?)\n?</code></pre>",
        r'<div class="cite-block"><button type="button" class="copy" aria-label="Copy">Copy</button><pre><code>\1</code></pre></div>',
        article,
        flags=re.S,
    )
    for n, label in enumerate(order, 1):
        note = md.renderInline(notes[label])
        article = article.replace(
            f"@@NOTE{n}@@",
            f'<label class="sn-ref" for="sn-{n}" aria-label="Note {n}">{n}</label>'
            f'<input type="checkbox" class="sn-toggle" id="sn-{n}">'
            f'<span class="sidenote" role="note"><span class="sn-num">{n}</span>{note}</span>',
        )
    leftover = re.findall(r"@@(?:BLOCK|NOTE)\d+@@", article)
    if leftover:
        raise SystemExit(f"unplaced blocks: {leftover}")

    title = source.stem
    toc_html = ['<ol class="toc-list">']
    open_sub = False
    for level, slug, label in toc:
        if level == 2:
            if open_sub:
                toc_html.append("</ol></li>")
                open_sub = False
            elif len(toc_html) > 1:
                toc_html.append("</li>")
            toc_html.append(f'<li><a href="#{slug}" data-target="{slug}">{label}</a>')
        else:
            if not open_sub:
                toc_html.append("<ol>")
                open_sub = True
            toc_html.append(f'<li><a href="#{slug}" data-target="{slug}">{label}</a></li>')
    toc_html.append("</ol></li></ol>" if open_sub else "</li></ol>")

    # Link previews: the opening paragraphs of the intro (the epigraph sits in a blockquote and is skipped).
    intro = re.sub(r"<blockquote.*?</blockquote>", "", article.split("<h2", 1)[0], flags=re.S)
    paragraphs = [html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in re.findall(r"<p>(.*?)</p>", intro, re.S)]
    description = " ".join(p for p in paragraphs if p) or title
    if len(description) > 350:
        cut = description[:350]
        end = cut.rfind(". ")
        description = cut[: end + 1] if end > 150 else cut.rsplit(" ", 1)[0] + "…"

    byline = html.escape(author)
    for link_label, link_url in byline_links:
        byline += (
            f' <span class="sep" aria-hidden="true">·</span> '
            f'<a href="{html.escape(link_url)}">{html.escape(link_label)}</a>'
        )

    page_url = PAGE_URL if out.name == "index.html" else f"{PAGE_URL.rstrip('/')}/{out.name}"
    image_alt = (
        "The Feynman prompt in vLLM: fixed tiles finish the sentence differently on H100 and B200; "
        "fleet-invariant kernels finish it the same way, with the same log-probability hash, on both."
        if out.name == "index.html"
        else f"{title}: bitwise H100 = B200 forward exactness paired with unconstrained backward passes."
    )
    page = (
        TEMPLATE.read_text(encoding="utf-8")
        .replace("{{title}}", html.escape(title))
        .replace("{{description}}", html.escape(description, quote=True))
        .replace("{{author}}", html.escape(author))
        .replace("{{url}}", html.escape(page_url))
        .replace("{{image}}", html.escape(og_image_url()))
        .replace("{{image_alt}}", html.escape(image_alt, quote=True))
        .replace("{{byline}}", byline)
        .replace("{{toc}}", "".join(toc_html))
        .replace("{{article}}", article)
    )
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out.name}: {len(toc)} sections, {len(blocks)} blocks, {len(order)} notes")


def og_image_url() -> str:
    """Preview image URL with a content hash, so chat apps refetch it whenever the image changes."""
    digest = hashlib.sha1((ASSETS / "og-image.png").read_bytes()).hexdigest()[:10]
    return f"{PAGE_URL.split('/writeup/')[0]}/assets/og-image.png?v={digest}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build write-up HTML from Obsidian Markdown.")
    ap.add_argument("source", nargs="?", type=Path, default=SOURCE)
    ap.add_argument("--out", type=Path, default=OUT)
    ns = ap.parse_args()
    src = ns.source if (ns.source.is_absolute() or ns.source.is_file()) else (HERE / ns.source)
    out = ns.out if (ns.out.is_absolute() or ns.out.parent != Path(".")) else (HERE / ns.out)
    build(src, out)

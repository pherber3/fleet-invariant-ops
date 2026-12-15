#!/usr/bin/env python3
"""Compile main_arxiv.pdf and main_icml2027_anon.pdf via pdflatex + bibtex
using the official ICML LaTeX style kit (icml2026.sty / icml2026.bst),
export static print-safe diagram PDFs, emit an arXiv-ready source tarball
(with .bbl), and build a scrubbed double-blind supplementary .zip.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from export_diagrams import DIAGRAM_INDICES, FIG_DIR, export_all
from replot_figures import replot_all

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
OUT_DIR = PAPER_DIR / "out"

SCRUB_RE = re.compile(
    r"(patrick\s+herbert|pherber3|pherbert340904|pherbert\.research@[^\s\"']+|patrick@[^\s\"']+|github\.com/pherber3[^\s\"']*)",
    re.I,
)
LATEX_WARN_RE = re.compile(r"(LaTeX Warning|Overfull \\hbox|Float too large)")

STYLE_FILES = (
    "icml2026.sty",
    "icml2026.bst",
    "fancyhdr.sty",
    "algorithm.sty",
    "algorithmic.sty",
)


def run_tex(jobname: str, arxiv_flag: bool) -> tuple[Path, str]:
    flag_cmd = r"\def\ISARXIV{1}" if arxiv_flag else r"\def\ISARXIV{0}"
    tex_input = rf"{flag_cmd}\input{{main.tex}}"

    env = os.environ.copy()
    miktex_bin = (
        Path.home()
        / "scoop"
        / "apps"
        / "miktex"
        / "current"
        / "texmfs"
        / "install"
        / "miktex"
        / "bin"
        / "x64"
    )
    if miktex_bin.exists():
        env["PATH"] = str(miktex_bin) + os.pathsep + env.get("PATH", "")

    pdflatex_bin = shutil.which("pdflatex", path=env["PATH"]) or "pdflatex"
    bibtex_bin = shutil.which("bibtex", path=env["PATH"]) or "bibtex"

    with tempfile.TemporaryDirectory() as tmpdir:
        build_dir = Path(tmpdir)

        def pdflatex() -> None:
            subprocess.run(
                [
                    pdflatex_bin,
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    f"-output-directory={build_dir}",
                    f"-jobname={jobname}",
                    tex_input,
                ],
                cwd=PAPER_DIR,
                env=env,
                check=True,
            )

        def aux_snapshot() -> tuple[bytes, bytes]:
            aux_p = build_dir / f"{jobname}.aux"
            out_p = build_dir / f"{jobname}.out"
            return (
                aux_p.read_bytes() if aux_p.exists() else b"",
                out_p.read_bytes() if out_p.exists() else b"",
            )

        pdflatex()
        subprocess.run([bibtex_bin, str(build_dir / jobname)], cwd=PAPER_DIR, env=env, check=True)
        pdflatex()
        prev_state = aux_snapshot()
        for _ in range(2):
            pdflatex()
            cur_state = aux_snapshot()
            if cur_state == prev_state:
                break
            prev_state = cur_state

        log_text = (build_dir / f"{jobname}.log").read_text(encoding="utf-8", errors="replace")
        warnings = [ln.strip() for ln in log_text.splitlines() if LATEX_WARN_RE.search(ln)]
        if warnings:
            raise RuntimeError(f"LaTeX warnings in {jobname}.log:\n  " + "\n  ".join(warnings))

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pdf_out = OUT_DIR / f"{jobname}.pdf"
        shutil.copy2(build_dir / f"{jobname}.pdf", pdf_out)
        bbl_src = build_dir / f"{jobname}.bbl"
        bbl_text = bbl_src.read_text(encoding="utf-8") if bbl_src.exists() else ""

    print(f"Built {pdf_out} (0 LaTeX warnings)")
    return pdf_out, bbl_text


def _add_text_to_tar(tf: tarfile.TarFile, arcname: str, text: str) -> None:
    data = text.encode("utf-8")
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def build_arxiv_tarball(bbl_text: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = OUT_DIR / "arxiv_source.tar.gz"
    main_txt = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")

    with tarfile.open(tar_path, "w:gz") as tf:
        _add_text_to_tar(tf, "main.tex", "\\def\\ISARXIV{1}\n" + main_txt)
        if bbl_text:
            _add_text_to_tar(tf, "main.bbl", bbl_text)
        for fname in (*STYLE_FILES, "references.bib"):
            fpath = PAPER_DIR / fname
            if fpath.exists():
                tf.add(fpath, arcname=fname)
        for pdf in sorted((PAPER_DIR / "figures").glob("*.pdf")):
            tf.add(pdf, arcname=f"figures/{pdf.name}")
    print(f"Built {tar_path}")
    return tar_path


def build_anon_supplement() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = OUT_DIR / "icml2027_anon_supplement.zip"
    include_dirs = ("src", "tests", "benchmarks")
    exclude_parts = {"__pycache__", ".pytest_cache", ".ruff_cache", "out", "_tmp_svg"}

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in include_dirs:
            base = REPO_ROOT / rel
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if not p.is_file():
                    continue
                if any(part in exclude_parts for part in p.parts):
                    continue
                if p.suffix in (".pyc", ".pyo"):
                    continue
                arc = p.relative_to(REPO_ROOT).as_posix()
                if p.suffix in (".py", ".json", ".md", ".txt", ".yaml", ".yml"):
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    scrubbed = SCRUB_RE.sub("ANONYMIZED", txt)
                    zf.writestr(arc, scrubbed.encode("utf-8"))
                else:
                    zf.write(p, arcname=arc)
    print(f"Built scrubbed anonymous supplement: {zip_path}")
    return zip_path


def main() -> None:
    if "--skip-diagrams" not in sys.argv:
        try:
            export_all()
        except FileNotFoundError:
            existing = [FIG_DIR / f"nondeterminism-visual-{idx}.pdf" for idx in DIAGRAM_INDICES]
            if all(p.exists() for p in existing):
                print("Inkscape not found; reusing existing pre-exported diagram PDFs in paper/figures/.")
            else:
                raise
    if "--skip-plots" not in sys.argv:
        replot_all()
    _, arxiv_bbl = run_tex("main_arxiv", arxiv_flag=True)
    run_tex("main_icml2027_anon", arxiv_flag=False)
    build_arxiv_tarball(arxiv_bbl)
    build_anon_supplement()


if __name__ == "__main__":
    main()

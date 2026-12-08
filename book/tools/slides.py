"""Render lecture slide pages referenced by the manuscript into PNG files.

Chapters reference a slide as ``assets/slides/lNN_pPPP.png`` (lecture NN,
1-based page PPP); this module renders exactly those pages.
"""

from __future__ import annotations

import re
from pathlib import Path

import fitz

REPO_ROOT = Path(__file__).resolve().parents[2]
LECTURES = REPO_ROOT / "lectures"
SLIDE_REF = re.compile(r"assets/slides/l(\d{2})_p(\d{3})\.png")


def slide_refs(markdown: str) -> set[tuple[int, int]]:
    """Return the (lecture, page) pairs referenced in ``markdown``."""
    return {(int(m[1]), int(m[2])) for m in SLIDE_REF.finditer(markdown)}


def slide_filename(lecture: int, page: int) -> str:
    return f"l{lecture:02d}_p{page:03d}.png"


def lecture_pdf(lecture: int, lectures_root: Path = LECTURES) -> Path:
    number = f"{lecture:02d}"
    matches = sorted(lectures_root.glob(f"*/lecture_{number}_*/lecture_{number}.pdf"))
    if not matches:
        raise FileNotFoundError(f"no slides found for Lecture {number}")
    return matches[0]


def lecture_page_count(lecture: int, lectures_root: Path = LECTURES) -> int:
    with fitz.open(lecture_pdf(lecture, lectures_root)) as document:
        return document.page_count


def render_slides(
    refs: set[tuple[int, int]], lectures_root: Path, out_dir: Path, dpi: int = 110
) -> list[Path]:
    """Render each referenced page once; existing PNGs are left untouched."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for lecture, page in sorted(refs):
        target = out_dir / slide_filename(lecture, page)
        if not target.exists():
            with fitz.open(lecture_pdf(lecture, lectures_root)) as document:
                pixmap = document[page - 1].get_pixmap(dpi=dpi)
                pixmap.save(target)
        written.append(target)
    return written

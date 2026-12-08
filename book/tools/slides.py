"""Render course slide pages referenced by the manuscript into PNG files.

Chapters reference a slide as ``assets/slides/<deck>_pPPP.png`` with a
1-based page PPP. The deck is ``lNN`` for the slides of Lecture NN or
``qaNN`` for the quiz answer slides of unit NN. This module renders exactly
the referenced pages.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[2]
LECTURES = REPO_ROOT / "lectures"
SLIDE_REF = re.compile(r"assets/slides/((?:l|qa)\d{2})_p(\d{3})\.png")


def slide_refs(markdown: str) -> set[tuple[str, int]]:
    """Return the (deck, page) pairs referenced in ``markdown``."""
    return {(m[1], int(m[2])) for m in SLIDE_REF.finditer(markdown)}


def slide_filename(deck: str, page: int) -> str:
    return f"{deck}_p{page:03d}.png"


def deck_pdf(deck: str, lectures_root: Path = LECTURES) -> Path:
    """Locate the PDF behind a deck name such as ``l02`` or ``qa01``."""
    if deck.startswith("qa"):
        pattern = f"a{int(deck[2:])}_*/quizzes/*_answer_slides.pdf"
    else:
        number = deck[1:]
        pattern = f"*/lecture_{number}_*/lecture_{number}.pdf"
    matches = sorted(lectures_root.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"no PDF found for slide deck {deck}")
    return matches[0]


def deck_page_count(deck: str, lectures_root: Path = LECTURES) -> int:
    with pymupdf.open(deck_pdf(deck, lectures_root)) as document:
        return document.page_count


def render_slides(
    refs: set[tuple[str, int]], lectures_root: Path, out_dir: Path, dpi: int = 110
) -> list[Path]:
    """Render each referenced page once; existing PNGs are left untouched."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for deck, page in sorted(refs):
        target = out_dir / slide_filename(deck, page)
        if not target.exists():
            with pymupdf.open(deck_pdf(deck, lectures_root)) as document:
                pixmap = document[page - 1].get_pixmap(dpi=dpi)
                pixmap.save(target)
        written.append(target)
    return written

"""Check the manuscript before building: images exist, sources are cited."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from book.tools.slides import (
    LECTURES,
    SLIDE_REF,
    deck_page_count,
    render_slides,
    slide_refs,
)

BOOK_ROOT = Path(__file__).resolve().parents[1]
MAIN_TEX = BOOK_ROOT / "main.tex"
INCLUDE = re.compile(r"^[^%\n]*\\include\{([^}]+)\}", re.MULTILINE)
BOOKFIG = re.compile(r"\\bookfig\b")
INCLUDEGRAPHICS = re.compile(r"\\includegraphics\b")


@dataclass(frozen=True)
class BookFig:
    line: int
    path: str
    caption: str
    source: str


def chapter_paths(main_tex: Path) -> list[Path]:
    """Chapters included by ``main_tex`` in order, skipping commented lines."""
    text = main_tex.read_text(encoding="utf-8")
    return [main_tex.parent / f"{name}.tex" for name in INCLUDE.findall(text)]


def _group(text: str, start: int, open_: str, close: str) -> tuple[str, int]:
    """Return the balanced group opening at ``start`` and the index after it."""
    depth = 0
    index = start
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == open_:
            depth += 1
        elif char == close:
            depth -= 1
            if depth == 0:
                return text[start + 1 : index], index + 1
        index += 1
    raise ValueError(f"unbalanced {open_}{close} at offset {start}")


def _skip_space(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def bookfigs(tex: str) -> list[BookFig]:
    """Parse every ``\\bookfig[width]{path}{caption}{source}`` call."""
    figures = []
    for match in BOOKFIG.finditer(tex):
        index = _skip_space(tex, match.end())
        if index < len(tex) and tex[index] == "[":
            _, index = _group(tex, index, "[", "]")
        args = []
        for _ in range(3):
            index = _skip_space(tex, index)
            if index >= len(tex) or tex[index] != "{":
                raise ValueError(f"\\bookfig at offset {match.start()} needs 3 args")
            arg, index = _group(tex, index, "{", "}")
            args.append(arg.strip())
        line = tex.count("\n", 0, match.start()) + 1
        figures.append(BookFig(line, args[0], args[1], args[2]))
    return figures


def lint_chapter(path: Path, root: Path, lectures_root: Path = LECTURES) -> list[str]:
    """Return human-readable problems found in one chapter."""
    tex = path.read_text(encoding="utf-8")
    errors: list[str] = []
    for match in INCLUDEGRAPHICS.finditer(tex):
        line = tex.count("\n", 0, match.start()) + 1
        errors.append(
            f"{path.name}:{line}: use \\bookfig instead of \\includegraphics "
            "so the image carries its source"
        )
    try:
        figures = bookfigs(tex)
    except ValueError as error:
        return [*errors, f"{path.name}: {error}"]
    page_counts: dict[str, int] = {}
    for fig in figures:
        where = f"{path.name}:{fig.line}"
        slide = SLIDE_REF.fullmatch(fig.path)
        if slide is not None:
            deck, page = slide[1], int(slide[2])
            if deck not in page_counts:
                page_counts[deck] = deck_page_count(deck, lectures_root)
            if not 1 <= page <= page_counts[deck]:
                errors.append(
                    f"{where}: {fig.path} is out of range; deck {deck} "
                    f"has {page_counts[deck]} pages"
                )
        elif not (root / fig.path).exists():
            errors.append(f"{where}: missing image {fig.path}")
        if not fig.source:
            errors.append(f"{where}: {fig.path} has an empty source")
    return errors


def lint_book(main_tex: Path = MAIN_TEX, lectures_root: Path = LECTURES) -> list[str]:
    """Render every referenced slide, then lint every included chapter."""
    root = main_tex.parent
    refs: set[tuple[str, int]] = set()
    errors: list[str] = []
    for chapter in chapter_paths(main_tex):
        if not chapter.exists():
            errors.append(f"main.tex includes missing chapter {chapter.name}")
            continue
        refs |= slide_refs(chapter.read_text(encoding="utf-8"))
        errors += lint_chapter(chapter, root, lectures_root)
    in_range = {
        (deck, page)
        for deck, page in refs
        if 1 <= page <= deck_page_count(deck, lectures_root)
    }
    render_slides(in_range, lectures_root, root / "assets" / "slides")
    return errors


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=MAIN_TEX)
    args = parser.parse_args(argv)
    errors = lint_book(args.main)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        raise SystemExit(f"{len(errors)} problems")
    print("manuscript lint passed")


if __name__ == "__main__":
    main()

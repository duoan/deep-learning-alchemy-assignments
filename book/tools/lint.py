"""Check the manuscript before building: images exist, sources are cited."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from book.tools.slides import (
    LECTURES,
    SLIDE_REF,
    lecture_page_count,
    render_slides,
    slide_refs,
)

BOOK_ROOT = Path(__file__).resolve().parents[1]
IMAGE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")
SOURCE_PREFIX = "来源："
SOURCE_WINDOW = 3


def lint_chapter(path: Path, root: Path, lectures_root: Path = LECTURES) -> list[str]:
    """Return human-readable problems found in one chapter."""
    errors: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    page_counts: dict[int, int] = {}
    for number, line in enumerate(lines, start=1):
        for match in IMAGE.finditer(line):
            target = match[1]
            where = f"{path.name}:{number}"
            slide = SLIDE_REF.fullmatch(target)
            if slide is not None:
                lecture, page = int(slide[1]), int(slide[2])
                if lecture not in page_counts:
                    page_counts[lecture] = lecture_page_count(lecture, lectures_root)
                if not 1 <= page <= page_counts[lecture]:
                    errors.append(
                        f"{where}: {target} is out of range; Lecture {lecture:02d} "
                        f"has {page_counts[lecture]} pages"
                    )
            elif not (root / target).exists():
                errors.append(f"{where}: missing image {target}")
            window = lines[number : number + SOURCE_WINDOW]
            if not any(w.strip().startswith(SOURCE_PREFIX) for w in window):
                errors.append(
                    f"{where}: {target} needs a '{SOURCE_PREFIX}' line within "
                    f"{SOURCE_WINDOW} lines"
                )
    return errors


def lint_book(config_path: Path, lectures_root: Path = LECTURES) -> list[str]:
    """Render every referenced slide, then lint every chapter in the config."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = config_path.parent
    chapters = [root / chapter for chapter in config["chapters"]]
    refs: set[tuple[int, int]] = set()
    errors: list[str] = []
    for chapter in chapters:
        refs |= slide_refs(chapter.read_text(encoding="utf-8"))
        errors += lint_chapter(chapter, root, lectures_root)
    in_range = {
        (lecture, page)
        for lecture, page in refs
        if 1 <= page <= lecture_page_count(lecture, lectures_root)
    }
    render_slides(in_range, lectures_root, root / "assets" / "slides")
    return errors


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BOOK_ROOT / "book.json")
    args = parser.parse_args(argv)
    errors = lint_book(args.config)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        raise SystemExit(f"{len(errors)} problems found")
    print("manuscript lint passed")


if __name__ == "__main__":
    main()

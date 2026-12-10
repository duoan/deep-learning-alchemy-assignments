"""Build the companion book PDF: lint, then compile main.tex with latexmk."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from book.tools.lint import MAIN_TEX, lint_book

BOOK_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = BOOK_ROOT / "Deep_Learning_Alchemy_Companion.pdf"


def build_pdf(main_tex: Path, out_pdf: Path) -> Path:
    """Compile ``main_tex`` with the .latexmkrc beside it and copy the PDF."""
    result = subprocess.run(
        ["latexmk", main_tex.name],
        cwd=main_tex.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    built = main_tex.parent / "build" / f"{main_tex.stem}.pdf"
    if result.returncode != 0 or not built.exists():
        log = main_tex.parent / "build" / f"{main_tex.stem}.log"
        raise RuntimeError(f"latexmk failed (exit {result.returncode}); see {log}")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(built, out_pdf)
    return out_pdf


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=MAIN_TEX)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    errors = lint_book(args.main)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(f"lint failed with {len(errors)} problems; not building")
    print(f"wrote {build_pdf(args.main, args.out)}")


if __name__ == "__main__":
    main()

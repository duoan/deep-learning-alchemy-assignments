"""Build the companion book PDF: Markdown -> pandoc -> Typst -> PDF."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pypandoc
import typst

from book.tools.lint import lint_book

BOOK_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = BOOK_ROOT / "template.typ"
PANDOC_TEMPLATE = BOOK_ROOT / "pandoc.typ"
MARKDOWN_FORMAT = (
    "markdown+tex_math_dollars+pipe_tables+implicit_figures-auto_identifiers-smart"
)


def build_pdf(
    chapters: list[Path],
    out_pdf: Path,
    root: Path,
    title: str = "",
    toc: bool = False,
) -> Path:
    """Compile chapters in order; image paths resolve relative to ``root``."""
    source = "\n\n".join(Path(c).read_text(encoding="utf-8") for c in chapters)
    extra_args = [
        "--standalone",
        f"--template={PANDOC_TEMPLATE}",
        f"--include-in-header={TEMPLATE}",
        "--wrap=none",
    ]
    if toc:
        extra_args += ["--toc", "--toc-depth=2"]
    if title:
        extra_args += ["--metadata", f"title={title}"]
    typst_source = pypandoc.convert_text(
        source, "typst", format=MARKDOWN_FORMAT, extra_args=extra_args
    )
    # Typst resolves image paths relative to the main file and forbids paths
    # outside the project root, so the generated source lives inside ``root``.
    main = Path(root) / ".book_build.typ"
    main.write_text(typst_source, encoding="utf-8")
    try:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        typst.compile(str(main), output=str(out_pdf), root=str(root))
    finally:
        main.unlink(missing_ok=True)
    return out_pdf


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BOOK_ROOT / "book.json")
    args = parser.parse_args(argv)
    errors = lint_book(args.config)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(f"lint failed with {len(errors)} problems; not building")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    chapters = [BOOK_ROOT / chapter for chapter in config["chapters"]]
    out = build_pdf(
        chapters, BOOK_ROOT / config["output"], BOOK_ROOT, config["title"], toc=True
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

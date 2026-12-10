from pathlib import Path

import pymupdf

from book.tools.lint import bookfigs, chapter_paths, lint_chapter
from book.tools.slides import render_slides, slide_refs

REPO_ROOT = Path(__file__).resolve().parents[1]
LECTURES = REPO_ROOT / "lectures"


def _chapter(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "chapters" / "ch.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def test_slide_refs_parsed() -> None:
    tex = (
        r"\bookfig{assets/slides/l02_p017.png}{a}{b} "
        r"\bookfig{assets/slides/qa01_p006.png}{c}{d}"
    )
    assert slide_refs(tex) == {("l02", 17), ("qa01", 6)}


def test_render_slides_writes_png(tmp_path: Path) -> None:
    paths = render_slides({("l02", 1), ("qa01", 6)}, LECTURES, tmp_path, dpi=40)
    assert [p.name for p in paths] == ["l02_p001.png", "qa01_p006.png"]
    assert pymupdf.open(paths[0]).page_count == 1


def test_bookfigs_reads_nested_braces_and_width() -> None:
    tex = (
        "x\n\\bookfig[0.5\\linewidth]{figures/a.pdf}\n"
        "  {说明 $\\frac{1}{2}$}\n  {我们的运行。}\n"
    )
    [fig] = bookfigs(tex)
    assert fig.line == 2
    assert fig.path == "figures/a.pdf"
    assert fig.caption == "说明 $\\frac{1}{2}$"
    assert fig.source == "我们的运行。"


def test_chapter_paths_skip_commented_includes(tmp_path: Path) -> None:
    main = tmp_path / "main.tex"
    main.write_text(
        "\\include{chapters/ch00}\n% \\include{chapters/ch09}\n"
        "\\include{chapters/ch01}\n",
        encoding="utf-8",
    )
    assert chapter_paths(main) == [
        tmp_path / "chapters" / "ch00.tex",
        tmp_path / "chapters" / "ch01.tex",
    ]


def test_missing_image_is_error(tmp_path: Path) -> None:
    chapter = _chapter(tmp_path, "\\bookfig{figures/x.pdf}{x}{测试。}\n")
    errors = lint_chapter(chapter, tmp_path, LECTURES)
    assert any("figures/x.pdf" in error for error in errors)


def test_figure_with_empty_source_is_error(tmp_path: Path) -> None:
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "x.pdf").write_bytes(b"pdf")
    chapter = _chapter(tmp_path, "\\bookfig{figures/x.pdf}{x}{ }\n")
    errors = lint_chapter(chapter, tmp_path, LECTURES)
    assert any("source" in error for error in errors)


def test_bare_includegraphics_is_error(tmp_path: Path) -> None:
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "x.pdf").write_bytes(b"pdf")
    chapter = _chapter(tmp_path, "\\includegraphics{figures/x.pdf}\n")
    errors = lint_chapter(chapter, tmp_path, LECTURES)
    assert any("\\bookfig" in error for error in errors)


def test_figure_with_source_is_clean(tmp_path: Path) -> None:
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "x.pdf").write_bytes(b"pdf")
    chapter = _chapter(tmp_path, "\\bookfig{figures/x.pdf}{x}{我们的运行。}\n")
    assert lint_chapter(chapter, tmp_path, LECTURES) == []


def test_page_out_of_range_is_error(tmp_path: Path) -> None:
    chapter = _chapter(tmp_path, "\\bookfig{assets/slides/l02_p999.png}{x}{L02。}\n")
    errors = lint_chapter(chapter, tmp_path, LECTURES)
    assert any("57" in error for error in errors)


def test_quiz_answer_page_out_of_range_is_error(tmp_path: Path) -> None:
    chapter = _chapter(tmp_path, "\\bookfig{assets/slides/qa01_p999.png}{x}{答案。}\n")
    errors = lint_chapter(chapter, tmp_path, LECTURES)
    assert any("52" in error for error in errors)

from pathlib import Path

import pymupdf

from book.tools.lint import lint_chapter
from book.tools.slides import render_slides, slide_refs

REPO_ROOT = Path(__file__).resolve().parents[1]
LECTURES = REPO_ROOT / "lectures"


def _chapter(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "chapters" / "ch.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def test_slide_refs_parsed() -> None:
    markdown = "![a](assets/slides/l02_p017.png) ![b](assets/slides/qa01_p006.png)"
    assert slide_refs(markdown) == {("l02", 17), ("qa01", 6)}


def test_render_slides_writes_png(tmp_path: Path) -> None:
    paths = render_slides({("l02", 1), ("qa01", 6)}, LECTURES, tmp_path, dpi=40)
    assert [p.name for p in paths] == ["l02_p001.png", "qa01_p006.png"]
    assert pymupdf.open(paths[0]).page_count == 1


def test_missing_image_is_error(tmp_path: Path) -> None:
    chapter = _chapter(tmp_path, "![x](figures/x.png)\n\n来源：测试。\n")
    errors = lint_chapter(chapter, tmp_path, LECTURES)
    assert any("figures/x.png" in error for error in errors)


def test_figure_without_source_is_error(tmp_path: Path) -> None:
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "x.png").write_bytes(b"png")
    chapter = _chapter(tmp_path, "![x](figures/x.png)\n\n正文。\n\n更多正文。\n")
    errors = lint_chapter(chapter, tmp_path, LECTURES)
    assert any("来源" in error for error in errors)


def test_figure_with_source_is_clean(tmp_path: Path) -> None:
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "x.png").write_bytes(b"png")
    chapter = _chapter(tmp_path, "![x](figures/x.png)\n\n来源：我们的运行。\n")
    assert lint_chapter(chapter, tmp_path, LECTURES) == []


def test_page_out_of_range_is_error(tmp_path: Path) -> None:
    chapter = _chapter(tmp_path, "![x](assets/slides/l02_p999.png)\n\n来源：L02。\n")
    errors = lint_chapter(chapter, tmp_path, LECTURES)
    assert any("57" in error for error in errors)


def test_quiz_answer_page_out_of_range_is_error(tmp_path: Path) -> None:
    chapter = _chapter(tmp_path, "![x](assets/slides/qa01_p999.png)\n\n来源：答案。\n")
    errors = lint_chapter(chapter, tmp_path, LECTURES)
    assert any("52" in error for error in errors)

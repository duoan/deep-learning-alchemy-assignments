import shutil
from pathlib import Path

import pymupdf
import pytest

from book.tools.build import build_pdf

BOOK_ROOT = Path(__file__).resolve().parents[1] / "book"

pytestmark = pytest.mark.skipif(
    shutil.which("latexmk") is None or shutil.which("xelatex") is None,
    reason="needs latexmk and xelatex",
)

MAIN = r"""\documentclass[a4paper, zihao=5, fontset=none]{ctexbook}
\input{preamble}
\begin{document}
\setcounter{chapter}{2}
\include{chapters/ch03}
\end{document}
"""

CHAPTER = r"""\chapter{优化}
学习率与批量大小一起出现在 $\eta / B$ 里，η ≈ 0.003。
\bookfig{figures/dot.pdf}{一个点}{测试。}
"""


def _tiny_pdf(path: Path) -> None:
    document = pymupdf.open()
    page = document.new_page(width=50, height=50)
    page.draw_circle((25, 25), 10, fill=(0, 0, 0))
    document.save(path)


def test_build_renders_chinese_math_and_chapter_figure_numbers(
    tmp_path: Path,
) -> None:
    shutil.copy(BOOK_ROOT / "preamble.tex", tmp_path)
    shutil.copy(BOOK_ROOT / ".latexmkrc", tmp_path)
    (tmp_path / "main.tex").write_text(MAIN, encoding="utf-8")
    (tmp_path / "chapters").mkdir()
    (tmp_path / "chapters" / "ch03.tex").write_text(CHAPTER, encoding="utf-8")
    (tmp_path / "figures").mkdir()
    _tiny_pdf(tmp_path / "figures" / "dot.pdf")

    out = build_pdf(tmp_path / "main.tex", tmp_path / "book.pdf")

    text = "".join(page.get_text() for page in pymupdf.open(out))
    # PDF text extraction does not preserve spacing, so compare without it.
    text = "".join(text.split())
    assert "学习率与批量大小" in text
    assert "第3章" in text
    assert "图3.1" in text
    assert "来源：测试。" in text

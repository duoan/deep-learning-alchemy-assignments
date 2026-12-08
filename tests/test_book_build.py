import struct
import zlib
from pathlib import Path

import pymupdf
import pytest

pytest.importorskip("pypandoc")
pytest.importorskip("typst")

from book.tools.build import build_pdf  # noqa: E402


def _tiny_png(path: Path) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    pixels = zlib.compress(b"\x00\xff\x00\x00")
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", pixels)
        + chunk(b"IEND", b"")
    )


def test_build_renders_chinese_and_math(tmp_path: Path) -> None:
    (tmp_path / "figures").mkdir()
    _tiny_png(tmp_path / "figures" / "dot.png")
    chapter = tmp_path / "ch01.md"
    chapter.write_text(
        "# 第一章\n\n学习率与批量大小一起出现在 $\\eta / B$ 里。\n\n"
        "![一个点](figures/dot.png)\n\n来源：测试。\n",
        encoding="utf-8",
    )
    out = build_pdf([chapter], tmp_path / "book.pdf", root=tmp_path)
    document = pymupdf.open(out)
    assert document.page_count >= 1
    text = "".join(page.get_text() for page in document)
    assert "学习率与批量大小" in text
    assert "第一章" in text
    # No blank leading page: the chapter starts on page one.
    assert "第一章" in document[0].get_text()


def test_figure_numbers_follow_chapter_title(tmp_path: Path) -> None:
    (tmp_path / "figures").mkdir()
    _tiny_png(tmp_path / "figures" / "dot.png")
    chapter = tmp_path / "ch03.md"
    chapter.write_text(
        "# 第 3 章 优化\n\n![一个点](figures/dot.png)\n\n来源：测试。\n",
        encoding="utf-8",
    )
    out = build_pdf([chapter], tmp_path / "book.pdf", root=tmp_path)
    text = "".join(page.get_text() for page in pymupdf.open(out)).replace("\xa0", " ")
    assert "图 3.1" in text

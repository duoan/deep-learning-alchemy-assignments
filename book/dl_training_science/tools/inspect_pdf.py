#!/usr/bin/env python3
"""Render every PDF page, make contact sheets, and record structural checks.

Requires PyMuPDF and Pillow. Contact sheets help locate layout defects; they
must be visually reviewed and do not replace reading equations at full size.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--dpi", type=int, default=120)
    ap.add_argument("--columns", type=int, default=4)
    ap.add_argument("--rows", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(args.pdf)
    report = {
        "file": args.pdf.name,
        "sha256": hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
        "pages": len(doc),
        "bookmarks": len(doc.get_toc()),
        "link_annotations": 0,
        "out_of_page_boxes": [],
        "empty_text_pages": [],
        "replacement_character_pages": [],
        "text_character_counts": [],
        "render_dpi": args.dpi,
    }
    pagepaths = []
    for i, page in enumerate(doc.pages()):
        txt = page.get_text()
        report["text_character_counts"].append(len(txt.strip()))
        if not txt.strip():
            report["empty_text_pages"].append(i + 1)
        if "\ufffd" in txt:
            report["replacement_character_pages"].append(i + 1)
        report["link_annotations"] += len(page.get_links())
        for block in page.get_text("blocks"):
            box = pymupdf.Rect(block[:4])
            if (
                box.x0 < -1
                or box.y0 < -1
                or box.x1 > page.rect.width + 1
                or box.y1 > page.rect.height + 1
            ):
                report["out_of_page_boxes"].append(
                    {
                        "page": i + 1,
                        "box": [box.x0, box.y0, box.x1, box.y1],
                        "text": block[4][:100],
                    }
                )
        target = args.out / f"page_{i + 1:03d}.png"
        page.get_pixmap(dpi=args.dpi, alpha=False).save(target)
        pagepaths.append(target)
    width, height, label = 280, 396, 24
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    size = args.columns * args.rows
    for begin in range(0, len(pagepaths), size):
        sheet = Image.new(
            "RGB", (args.columns * width, args.rows * (height + label)), (224, 228, 230)
        )
        draw = ImageDraw.Draw(sheet)
        for j, path in enumerate(pagepaths[begin : begin + size]):
            with Image.open(path) as image:
                image.thumbnail((width - 12, height - 8))
                x = (j % args.columns) * width + (width - image.width) // 2
                y = (j // args.columns) * (height + label) + 4
                sheet.paste(image, (x, y))
            draw.text(
                (
                    (j % args.columns) * width + 10,
                    (j // args.columns) * (height + label) + height,
                ),
                f"Page {begin + j + 1}",
                font=font,
                fill=(25, 45, 55),
            )
        sheet.save(
            args.out
            / f"contact_{begin + 1:03d}_{min(begin + size, len(pagepaths)):03d}.png"
        )
    (args.out / "checks.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "text_character_counts"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

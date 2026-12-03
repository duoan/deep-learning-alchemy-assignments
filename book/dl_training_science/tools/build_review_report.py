#!/usr/bin/env python3
"""Build the expert review report with the book's typography and references."""

import json
import shutil
import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
book = import_module("rebuild_book")

folder = ROOT / "build" / "review"
folder.mkdir(parents=True, exist_ok=True)
refs = {}
for volume in range(1, 5):
    _, entries = book.load_volume(volume)
    refs.update(entries)
for key, ref in refs.items():
    if "url" in ref:
        authors = ref.get("authors", "")
        if isinstance(authors, list):
            authors = ", ".join(authors)
        if key == "V1MIXEDPRECISION":
            authors = "P. Micikevicius et al."
        authors = authors.rstrip(".")
        ref["entry"] = (
            f"{authors}. **{ref['title']}**. {ref.get('year', '')}.\n\n<{ref['url']}>"
        )
source = ROOT / "review" / "Expert_Review_Report.md"
text, used = book.resolve_references(
    source.read_text(),
    refs,
    include_unused=False,
    verification_note=(
        "本报告引用原始论文与官方文档。来源核对针对本轮审稿涉及的具体主张，"
        "不表示复现了各论文的全部实验。输出头规范反例、舍入和裁剪反例、"
        "masked目标反例及统计量的闭式算术分别由正文推导。"
        "详细逐章记录见随书分项审稿报告。"
    ),
)
(folder / "manuscript.md").write_text(text)
(folder / "references.json").write_text(
    json.dumps(used, ensure_ascii=False, indent=2) + "\n"
)
preamble = (
    book.PREAMBLE.replace("@@LEFT@@", "全书专家视角审稿与修订报告")
    .replace("@@RIGHT@@", "2026年11月25日")
    .replace("@@TITLE@@", "深度学习训练机制与实验科学：全书审稿报告")
)
preamble = "\n".join(line for line in preamble.splitlines() if r"\chapter" not in line)
preamble += r"""
\apptocmd{\tableofcontents}{\clearpage}{}{}
"""
(folder / "preamble.tex").write_text(preamble)
(folder / "cover.tex").write_text(r"""
\begin{titlepage}
\thispagestyle{empty}
\vspace*{15mm}
{\sffamily\fontsize{11}{17}\selectfont 深度学习训练机制与实验科学\par}
\vspace{14mm}
{\color{BookAccent}\rule{26mm}{1.3pt}}\par
\vspace{9mm}
{\sffamily\bfseries\color{BookInk}\fontsize{29}{41}\selectfont
全书专家视角审稿\par 与修订报告\par}
\vspace{11mm}
{\sffamily\fontsize{16}{23}\selectfont 从第一性原理到真实训练系统\par}
\vspace{12mm}
{\fontsize{12}{21}\selectfont
优化动力学 ／ 信号传播与结构\par
数值与分布式执行 ／ 目标与统计证据\par}
\vspace{14mm}
\begin{minipage}{0.92\textwidth}
\fontsize{11}{19}\selectfont
逐章审阅原四卷48章；\par
用可复核的反例定位诊断与实现边界；\par
将修订直接落实到正文、习题和研究索引。\par
\end{minipage}
\vfill
{\fontsize{9.5}{16}\selectfont
审稿与修订日期：2026年11月25日\par
保留原数值实验；新增闭式推导与确定性算术核对\par
完整逐项意见、证据与验收记录随源码提供\par}
\vspace{5mm}
\end{titlepage}
""")
command = book.command_pandoc("pandoc")
command = [
    arg.replace("--top-level-division=chapter", "--top-level-division=section").replace(
        "documentclass=book", "documentclass=article"
    )
    for arg in command
]
# Remove the book-only class option together with its -V flag.
idx = command.index("classoption=openany")
del command[idx - 1 : idx + 1]
book.run(command, folder, "build-pandoc.log")
for number in range(1, 4):
    book.run(
        [
            "xelatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-file-line-error",
            "manuscript.tex",
        ],
        folder,
        f"build-pass{number}.log",
    )
    print(f"review: XeLaTeX pass {number}/3", flush=True)
destination = ROOT / "review" / "Expert_Review_Report.pdf"
shutil.copy2(folder / "manuscript.pdf", destination)
print(f"Wrote {destination}; linked references: {len(used)}", flush=True)

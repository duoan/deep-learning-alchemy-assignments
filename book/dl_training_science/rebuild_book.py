#!/usr/bin/env python3
"""Build the four volumes, the combined textbook, or the stability chapters.

Run `python rebuild_book.py --target all`. This script resolves all paths
relative to itself, composes linked references and image paths, calls Pandoc,
and compiles each selected PDF with three XeLaTeX passes. It does not rerun
experiments or rewrite the editable source manuscripts. Use `--target stability`
to extract Volume 1, Chapters 13-15 as a separate booklet; `all` retains its original
scope of the four volumes and their combined edition.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TypedDict


class BookEdition(TypedDict):
    title: str
    lines: list[str]
    subtitle: list[str]
    filename: str


class VolumeEdition(BookEdition):
    cn: str


ROOT = Path(__file__).resolve().parent
META = {
    1: VolumeEdition(
        cn="第一卷",
        title="优化动力学与训练效率",
        lines=["优化动力学", "与训练效率"],
        subtitle=["有限步随机优化与批量效应", "尺度几何、参数化与矩阵更新"],
        filename="Vol1_Optimization_Dynamics_DeepDive.pdf",
    ),
    2: VolumeEdition(
        cn="第二卷",
        title="非线性损失几何与训练轨迹",
        lines=["非线性损失几何", "与训练轨迹"],
        subtitle=["对称性、河谷与平均模型", "稳定性边缘、中心流与曲率测量"],
        filename="Vol2_Loss_Landscapes_and_EoS_DeepDive.pdf",
    ),
    3: VolumeEdition(
        cn="第三卷",
        title="信号传播、时间记忆与可用容量",
        lines=["信号传播、时间记忆", "与可用容量"],
        subtitle=["前向尺度、反向传播与残差结构", "记忆、表达、输出头与条件计算"],
        filename="Vol3_Signal_Propagation_and_Capacity_DeepDive.pdf",
    ),
    4: VolumeEdition(
        cn="第四卷",
        title="泛化、数据效率与目标变化",
        lines=["泛化、数据效率", "与目标变化"],
        subtitle=["有限数据、集成与时间一致的评价", "策略梯度、轨迹校正与代理奖励"],
        filename="Vol4_Generalization_RL_and_CrossDomain_DeepDive.pdf",
    ),
}
BOOK_TITLE = "深度学习训练机制与实验科学"
STABILITY_META = BookEdition(
    title="从第一性原理诊断与修复训练失稳",
    lines=["从第一性原理", "诊断与修复训练失稳"],
    subtitle=["训练数轮后为何失稳", "异常冲击、真实更新与机制对应的修复"],
    filename="Training_Stability_First_Principles.pdf",
)
CITE = re.compile(r"\[(V[1-4][A-Z0-9]+)\]")
IMAGE = re.compile(r"(\]\()(research/[^\s)]+)(\))")


def load_volume(n: int):
    folder = ROOT / f"vol{n}"
    text = (folder / "manuscript.md").read_text(encoding="utf-8")
    refs = json.loads((folder / "references.json").read_text(encoding="utf-8"))
    if not isinstance(refs, dict):
        raise ValueError(f"vol{n}/references.json must be an object")
    return text, refs


def reference_entry(ref: dict) -> str:
    if "entry" in ref:
        value = ref["entry"]
    else:
        authors = ref.get("authors", "")
        if isinstance(authors, list):
            authors = ", ".join(authors)
        value = f"{authors}. **{ref['title']}**. {ref.get('year', '')}. {ref.get('url', '')} 。{ref.get('note', '')}"
    # The source entries use bare URLs; angle brackets give stable PDF links.
    return re.sub(
        r"(?<![<(])https?://[^\s<>，。；]+", lambda m: "<" + m[0] + ">", value
    )


def resolve_references(
    text: str,
    refs: dict,
    *,
    include_unused: bool = True,
    verification_note: str | None = None,
) -> tuple[str, list]:
    used = list(dict.fromkeys(CITE.findall(text)))
    unknown = set(used) - set(refs)
    if unknown:
        raise ValueError("Missing reference entries: " + ", ".join(sorted(unknown)))
    order = used + ([key for key in refs if key not in used] if include_unused else [])
    # Exact duplicate source URLs receive one bibliography entry in the
    # combined book. Keep every manuscript key as an alias, and preserve
    # additional evidence-scope notes from the individual volumes.
    groups = []
    signatures = {}
    for key in order:
        ref = refs[key]
        source = ref.get("entry", ref.get("url", ""))
        urls = tuple(re.findall(r"https?://[^\s<>，。；]+", source))
        signature = urls or ("key:" + key,)
        if signature not in signatures:
            signatures[signature] = len(groups)
            groups.append([])
        groups[signatures[signature]].append(key)
    numbers = {key: i + 1 for i, group in enumerate(groups) for key in group}
    text = CITE.sub(lambda m: f"[\\[{numbers[m[1]]}\\]](#source-{numbers[m[1]]})", text)
    text += "\n\n# 参考文献与证据范围\n\n"
    if verification_note is None:
        verification_note = (
            "以下为课程官方材料、原始论文、作者材料或官方实现。资料核验日期为 "
            "2026 年 11 月 23 日。每项说明用于界定它在正文中支持的范围。"
            "随书合成实验以对应脚本与结果文件为复现依据，引用文献并不表示已经复现其中的全部训练。"
        )
        if "V1BAISPIKES" in refs:
            verification_note += (
                "本版第一卷第13章新增资料核验于 2026 年 11 月 24 日；"
                "第14章异常样本专题与第15章真实更新专题新增资料核验于 2026 年 11 月 25 日。"
                "原版旧来源保留 11 月 23 日的核验范围，第13章来源保留其 11 月 24 日范围；"
                "不将本次增补日期视为全部旧来源重新核验。新增章以解析推导、手算和实现定义组织诊断。"
            )
        verification_note += (
            "全书专家审稿修订于 2026 年 11 月 25 日完成；本轮对新增材料和高风险主张作针对性来源核对，"
            "各条目保留具体版本与支持范围，不声称逐篇重新复现全部引用。"
        )
    text += verification_note + "\n\n"
    entries = []
    for group in groups:
        key = group[0]
        number = numbers[key]
        entry = reference_entry(refs[key])
        for alias in group[1:]:
            note = refs[alias].get("note", "")
            if note and note not in entry:
                entry += " 补充证据范围：" + note
        text += f"::: {{#source-{number}}}\n**[{number}]** {entry}\n:::\n\n"
        entries.append(
            dict(
                number=number, key=key, aliases=group, combined_entry=entry, **refs[key]
            )
        )
    return text, entries


def chapter_intro(n: int) -> str:
    if n == 1:
        return ""  # Volume 1 includes its edited introduction in the manuscript.
    opening = {
        2: (
            "第一卷从更新方程出发。本卷追问：当参数移动之后，损失几何也随之变化，"
            "静态二次模型的预测会怎样改变？我们从网络对称性与插值路径进入，"
            "逐步研究河谷、平均模型、稳定性边缘与中心流，最后把这些概念落实到可靠的曲率测量。"
        ),
        3: (
            "训练能够改变什么，取决于模型能够传递、保存和利用什么。本卷把信号尺度、"
            "反向 Jacobian、时间记忆与函数表达联系起来，同时保留它们的区别。"
            "我们从初始化的平均场模型走到残差和混合结构，再进入注意力、门控、"
            "Delta 更新、深度表达、输出头和参数共享。"
        ),
        4: (
            "训练损失下降之后，仍然需要回答：它改善了哪个分布上的什么目标？"
            "本卷先研究独立数据、重复曝光、集成与时间评价，再讨论事件预测的迁移。"
            "强化学习作为后半卷的独立部分展开，因为策略改变会同时改变数据分布，"
            "目标与估计量必须从轨迹概率重新推导。"
        ),
    }
    return (
        f"# {META[n]['cn']}阅读指南\n\n{opening[n]}\n\n"
        f"本卷属于《{BOOK_TITLE}》，以 Stanford CS312 *Deep Learning Alchemy* "
        "2026 年秋季课程与原始论文为研究起点，采用独立推导、反例和 CPU 合成实验展开。"
        "具体来源和证据范围见各章引用及卷末参考文献。\n\n"
        "每章的习题均附解析。建议先预测结果，再阅读答案；随后运行对应实验，"
        "只改变一个关键条件，检查原来的解释何时失效。真实模型与目标任务上的结论，"
        "仍应由本任务的保留评价和实际训练证据确认。\n\n"
    )


def prepare_text(target: str):
    if target == "stability":
        raw, refs = load_volume(1)
        start = re.search(r"^# 第13章(?=\s|$).*$", raw, re.MULTILINE)
        chapter14 = re.search(r"^# 第14章(?=\s|$).*$", raw, re.MULTILINE)
        chapter15 = re.search(r"^# 第15章(?=\s|$).*$", raw, re.MULTILINE)
        end = re.search(r"^# 附录A(?=\s|$).*$", raw, re.MULTILINE)
        if (
            start is None
            or chapter14 is None
            or chapter15 is None
            or end is None
            or not start.start() < chapter14.start() < chapter15.start() < end.start()
        ):
            raise ValueError(
                "The stability target requires Chapters 13, 14, 15, then '# 附录A …' "
                "in vol1/manuscript.md; finish all three chapters before building it."
            )
        text = raw[start.start() : end.start()].strip() + "\n"
        text = IMAGE.sub(lambda m: m[1] + "../../vol1/" + m[2] + m[3], text)
        return resolve_references(
            text,
            refs,
            include_unused=False,
            verification_note=(
                "本专题覆盖第13至15章，仅列出三章实际引用的原始论文、作者材料或官方实现。"
                "原版来源保留 2026 年 11 月 23 日的核验范围；第13章稳定性增补资料保留 "
                "11 月 24 日的核验范围；第14至15章新增资料核验于 11 月 25 日。"
                "不将封面更新日期视为全部旧引用在该日重新核验。"
                "各条目的发表、更新或查阅日期及证据范围均保持原文。"
                "引用文献不表示已经复现其中的全部训练，机制推导也不等于对具体训练故障的确诊。"
            ),
        )
    if target != "complete":
        n = int(target)
        raw, refs = load_volume(n)
        text = chapter_intro(n) + raw
        text = IMAGE.sub(lambda m: m[1] + f"../../vol{n}/" + m[2] + m[3], text)
        text, entries = resolve_references(text, refs)
        return text, entries
    text = (
        (ROOT / "shared/foreword.md").read_text()
        + "\n\n"
        + (ROOT / "shared/notation.md").read_text()
    )
    refs = {}
    for n in range(1, 5):
        raw, volume_refs = load_volume(n)
        if n == 1:
            raw = raw[raw.index("# 第1章") :]
        raw = IMAGE.sub(lambda m: m[1] + f"../../vol{n}/" + m[2] + m[3], raw)
        text += (
            f"\n\n\\clearpage\n\\renewcommand{{\\bookpartlabel}}{{{META[n]['cn']}}}\n"
            f"\\part{{{META[n]['cn']}　{META[n]['title']}}}\n\n" + raw
        )
        overlap = set(refs) & set(volume_refs)
        if overlap:
            raise ValueError("Duplicate reference keys: " + ", ".join(overlap))
        refs.update(volume_refs)
    index = ROOT / "shared/research_index.md"
    if index.exists():
        index_text = re.sub(
            r"(?m)^(# )",
            lambda m: "\\bookmarksetup{startatroot}\n\n" + m[1],
            index.read_text(),
        )
        text += (
            "\n\n\\clearpage\n\\renewcommand{\\bookpartlabel}{综合索引}\n" + index_text
        )
    text += "\n\n\\clearpage\n\\renewcommand{\\bookpartlabel}{参考文献}\n\\bookmarksetup{startatroot}\n"
    return resolve_references(text, refs)


PREAMBLE = r"""\XeTeXlinebreaklocale "zh"
\XeTeXlinebreakskip=0pt plus 0.7pt
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt plus 1pt minus 1pt}
\setlength{\emergencystretch}{3em}
\widowpenalty=10000
\clubpenalty=10000
\displaywidowpenalty=10000
\allowdisplaybreaks[1]
\definecolor{BookInk}{HTML}{143D4A}
\definecolor{BookAccent}{HTML}{C47B43}
\usepackage{titlesec}
\titleformat{\chapter}[hang]{\sffamily\bfseries\fontsize{22}{29}\selectfont}{}{0pt}{}
\titlespacing*{\chapter}{0pt}{0pt}{18pt}
\titleformat{\section}{\sffamily\bfseries\fontsize{14}{19}\selectfont}{}{0pt}{}
\titlespacing*{\section}{0pt}{16pt plus 2pt minus 2pt}{7pt}
\titleformat{\subsection}{\sffamily\bfseries\fontsize{11.5}{16}\selectfont}{}{0pt}{}
\titlespacing*{\subsection}{0pt}{11pt}{5pt}
\usepackage{fancyhdr}
\pagestyle{fancy}
\newcommand{\bookpartlabel}{@@RIGHT@@}
\fancyhf{}
\fancyhead[L]{\sffamily\fontsize{8}{10}\selectfont @@LEFT@@}
\fancyhead[R]{\sffamily\fontsize{8}{10}\selectfont \bookpartlabel}
\fancyfoot[C]{\sffamily\small\thepage}
\renewcommand{\headrulewidth}{0.3pt}
\setlength{\headheight}{15pt}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\sffamily\small\thepage}\renewcommand{\headrulewidth}{0pt}}
\usepackage{caption}
\captionsetup{labelformat=empty,font=small,skip=6pt}
\renewcommand{\arraystretch}{1.2}
\setlength{\tabcolsep}{5pt}
\usepackage{etoolbox}
\usepackage{needspace}
\usepackage{placeins}
\AtBeginEnvironment{longtable}{\fontsize{9.2}{13.8}\selectfont}
\usepackage{fvextra}
\RecustomVerbatimEnvironment{Verbatim}{Verbatim}{breaklines,fontsize=\small}
\AtBeginDocument{\hypersetup{pdftitle={@@TITLE@@},pdfauthor={独立中文研究教材},
  pdfsubject={深度学习 优化动力学 损失几何 信号传播 泛化 实验方法},
  bookmarksopen=false,bookmarksdepth=1,bookmarksnumbered=false}}
"""


def cover(target: str) -> str:
    body = (
        "从训练现象出发，建立解释；\\par\n"
        "从明确假设出发，逐步推导；\\par\n"
        "用可复现实验检验预测，形成研究判断。\\par"
    )
    sources = "以 Stanford CS312 Deep Learning Alchemy 与原始论文为研究起点"
    methods = "数学推导、反例、习题解析与 CPU 数值实验"
    verification_date = "2026 年 11 月 23 日"
    if target == "complete":
        top = "独立中文研究教材"
        lines = ["深度学习训练机制", "与实验科学"]
        volume = "四卷合订本"
        subtitles = ["优化动力学 ／ 非线性损失几何", "信号与容量 ／ 泛化与目标变化"]
    elif target == "stability":
        top = BOOK_TITLE
        lines = STABILITY_META["lines"]
        volume = "第一卷第13至15章 · 专题独立册"
        subtitles = STABILITY_META["subtitle"]
        body = (
            "从训练现象出发，追踪因果；\\par\n"
            "从更新方程出发，区分机制；\\par\n"
            "根据首个失效环节，选择有边界的修复。\\par"
        )
        sources = "以原始论文、官方实现和数值计算定义为依据"
        methods = "训练失稳、异常冲击与真实更新：第一性原理诊断"
        verification_date = "2026 年 11 月 25 日（审稿修订；各来源范围见书目）"
    else:
        n = int(target)
        top = BOOK_TITLE
        lines = META[n]["lines"]
        volume = META[n]["cn"]
        subtitles = META[n]["subtitle"]
    if target != "stability":
        verification_date = "2026 年 11 月 25 日（审稿修订）；各来源核验范围见书目"
    titlelines = "\\par\n".join(lines) + "\\par"
    sublines = "\\par\n".join(subtitles) + "\\par"
    return (
        r"""\begin{titlepage}
\thispagestyle{empty}
\vspace*{15mm}
{\sffamily\fontsize{11}{17}\selectfont @@TOP@@\par}
\vspace{14mm}
{\color{BookAccent}\rule{26mm}{1.3pt}}\par
\vspace{9mm}
{\sffamily\bfseries\color{BookInk}\fontsize{29}{41}\selectfont @@LINES@@}
\vspace{11mm}
{\sffamily\fontsize{16}{23}\selectfont @@VOLUME@@\par}
\vspace{12mm}
{\fontsize{12}{21}\selectfont @@SUBLINES@@}
\vspace{14mm}
\begin{minipage}{0.92\textwidth}
\fontsize{11}{19}\selectfont
@@BODY@@
\end{minipage}
\vfill
{\fontsize{9.5}{16}\selectfont
@@SOURCES@@\par
@@METHODS@@\par
资料核验日期：@@VERIFICATION_DATE@@\par}
\vspace{5mm}
\end{titlepage}
""".replace("@@TOP@@", top)
        .replace("@@LINES@@", titlelines)
        .replace("@@VOLUME@@", volume)
        .replace("@@SUBLINES@@", sublines)
        .replace("@@BODY@@", body)
        .replace("@@SOURCES@@", sources)
        .replace("@@METHODS@@", methods)
        .replace("@@VERIFICATION_DATE@@", verification_date)
    )


def command_pandoc(exe: str) -> list[str]:
    return [
        exe,
        "manuscript.md",
        "-o",
        "manuscript.tex",
        "--standalone",
        "--top-level-division=chapter",
        "--toc",
        "--toc-depth=1",
        "--no-highlight",
        "-V",
        "documentclass=book",
        "-V",
        "classoption=oneside",
        "-V",
        "classoption=openany",
        "-V",
        "fontsize=11pt",
        "-V",
        "papersize=a4",
        "-V",
        "mainfont=Noto Serif CJK SC",
        "-V",
        "sansfont=Noto Sans CJK SC",
        "-V",
        "mainfontoptions=ItalicFont=Noto Serif CJK SC",
        "-V",
        "monofont=DejaVu Sans Mono",
        "-V",
        "monofontoptions=Scale=0.83",
        "-V",
        "mathfont=Latin Modern Math",
        "-V",
        "linestretch=1.16",
        "-V",
        "geometry=left=23mm,right=23mm,top=23mm,bottom=23mm",
        "-V",
        "colorlinks=true",
        "-V",
        "linkcolor=black",
        "-V",
        "urlcolor=RoyalBlue",
        "-V",
        "microtypeoptions=protrusion=false",
        "-V",
        "toccolor=black",
        "-V",
        "toc-title=目录",
        "--include-in-header=preamble.tex",
        "--include-before-body=cover.tex",
    ]


def run(command: list[str], folder: Path, logfile: str):
    with (folder / logfile).open("wb") as output:
        done = subprocess.run(
            command, cwd=folder, stdout=output, stderr=subprocess.STDOUT
        )
    if done.returncode:
        tail = (folder / logfile).read_text(errors="replace").splitlines()[-70:]
        raise RuntimeError("\n".join(tail) + f"\nFull log: {folder / logfile}")


def build(target: str, pandoc: str, xelatex: str, prepare_only: bool):
    text, refs = prepare_text(target)
    folder = (
        ROOT
        / "build"
        / (target if target in ("complete", "stability") else "vol" + target)
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manuscript.md").write_text(text)
    (folder / "references.json").write_text(
        json.dumps(refs, ensure_ascii=False, indent=2)
    )
    if target == "complete":
        left, right, title = BOOK_TITLE, "全书导读", BOOK_TITLE + " 四卷合订本"
    elif target == "stability":
        left = title = STABILITY_META["title"]
        right = "训练稳定性专题"
    else:
        left = META[int(target)]["title"]
        right = META[int(target)]["cn"]
        title = right + " " + left
    preamble = (
        PREAMBLE.replace("@@LEFT@@", left)
        .replace("@@RIGHT@@", right)
        .replace("@@TITLE@@", title)
    )
    if target == "complete":
        preamble += r"""
\pretocmd{\tableofcontents}{\begingroup\small}{}{}
\apptocmd{\tableofcontents}{\endgroup}{}{}
"""
    (folder / "preamble.tex").write_text(preamble)
    (folder / "cover.tex").write_text(cover(target))
    run(command_pandoc(pandoc), folder, "build-pandoc.log")
    print(
        f"{target}: composed Markdown, TeX and {len(refs)} linked references",
        flush=True,
    )
    if prepare_only:
        return
    for p in range(1, 4):
        run(
            [
                xelatex,
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-file-line-error",
                "manuscript.tex",
            ],
            folder,
            f"build-pass{p}.log",
        )
        print(f"{target}: XeLaTeX pass {p}/3", flush=True)
    destination = ROOT / "pdf"
    destination.mkdir(exist_ok=True)
    if target == "complete":
        filename = "Deep_Learning_Training_Science_Complete.pdf"
    elif target == "stability":
        filename = STABILITY_META["filename"]
    else:
        filename = META[int(target)]["filename"]
    shutil.copy2(folder / "manuscript.pdf", destination / filename)
    print("Wrote " + str(destination / filename), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        choices=["all", "1", "2", "3", "4", "complete", "stability"],
        default="all",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Generate Markdown and TeX, without XeLaTeX",
    )
    parser.add_argument("--pandoc", default="pandoc")
    parser.add_argument("--xelatex", default="xelatex")
    args = parser.parse_args()
    names = [args.pandoc] + ([] if args.prepare_only else [args.xelatex])
    for name in names:
        if shutil.which(name) is None:
            parser.error(f"Executable not found: {name}")
    targets = (
        ["1", "2", "3", "4", "complete"] if args.target == "all" else [args.target]
    )
    try:
        for target in targets:
            build(target, args.pandoc, args.xelatex, args.prepare_only)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

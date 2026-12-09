# CS312 自学伴读

这本书跟着课程的讲次走，每章包括：开场现象、直觉与机制、关键论文、作业实验（我们自己在 Modal 上的运行）、测验解析和本章小结。目标是不看课程幻灯片和录像，只读这本书也能学懂 CS312。仅供个人学习使用：书中逐字嵌入了课程幻灯片和测验，每处都注明了出处。

编译出的 PDF 是 `book/Deep_Learning_Alchemy_Companion.pdf`。

## 目录结构

| 路径 | 内容 |
|:--|:--|
| `main.tex` | 全书入口：标题页、目录、按顺序 `\include` 各章 |
| `preamble.tex` | 版式、字体和宏（`\bookfig`、`\source`、`paperbox`、`quotebox`、`codeblock`） |
| `chapters/chNN_*.tex` | 正文，一章一个文件。文件顶部的 `%` 注释是该章大纲 |
| `figures/chNN_*.py` | 生成该章图表的脚本；输出 PDF 到 `figures/chNN/` |
| `rundata/` | 从 Modal 拉下来并压缩过的运行数据（`a1/`）和课程提供的数据（`a2/course/`） |
| `assets/slides/` | 从课程 PDF 渲染出的幻灯片页面（检查稿件时自动生成） |
| `tools/` | 拉数据、检查稿件、编译的工具 |
| `build/` | LaTeX 中间文件（不提交） |

## 写法约定

- 图片一律用 `\bookfig[宽度]{路径}{图注}{来源}`，来源是必填参数，编译时显示为“来源：……”。表格等其他内容的出处用 `\source{……}`。
- 引用幻灯片：路径写 `assets/slides/l02_p016.png` 表示 Lecture 02 第 16 页，`qa01_p006.png` 表示第 1 单元测验答案幻灯片第 6 页。检查稿件时会自动渲染这些页面。
- 论文速读用 `\begin{paperbox}{标题} …… \end{paperbox}`；引用的题目、原文用 `quotebox`。
- 图默认固定在写的位置（`preamble.tex` 里的 `\floatplacement{figure}{H}`），改成 `htbp` 就会浮动。
- 节号由 LaTeX 自动编；正文里交叉引用写“3.6 节”这类文字。

## 拉取运行数据

运行的指标保存在 Modal volume `volume-dl_alchemy` 里。原始数据缓存在仓库根目录的 `cache/book_runs/`（不提交）：

```sh
uv run python -m book.tools.runs fetch --volume volume-dl_alchemy --out book/rundata/a1
```

加 `--offline` 只用本地缓存，不访问 Modal。

## 生成图表

```sh
uv run python -m book.figures.ch00_concepts
uv run python -m book.figures.ch01_concepts
uv run python -m book.figures.ch02_a1
uv run python -m book.figures.ch02_variation
uv run python -m book.figures.ch03_a2
```

## 检查与编译

需要 XeLaTeX、ctex 和 latexmk（Ubuntu：`sudo apt install texlive-xetex texlive-lang-chinese latexmk`）。

```sh
uv run python -m book.tools.build
```

先检查稿件（图片是否存在、来源是否为空、幻灯片页码是否越界，并渲染用到的幻灯片），再在 `book/` 里运行 `latexmk`，最后把 `build/main.pdf` 复制成 `Deep_Learning_Alchemy_Companion.pdf`。调版式时也可以直接在 `book/` 里运行 `latexmk`。

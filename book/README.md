# CS312 自学伴读

这本书跟着课程的讲次走，每章包括：开场现象、直觉与机制、关键论文、作业实验（我们自己在 Modal 上的运行）、测验解析和本章小结。目标是不看课程幻灯片和录像，只读这本书也能学懂 CS312。仅供个人学习使用：书中逐字嵌入了课程幻灯片和测验，每处都注明了出处。

编译出的 PDF 是 `book/Deep_Learning_Alchemy_Companion.pdf`。

## 目录结构

| 路径 | 内容 |
|:--|:--|
| `book.json` | 书名、输出文件名、章节顺序 |
| `chapters/chNN_*.md` | 正文。每个文件顶部的 HTML 注释是该章大纲 |
| `figures/chNN_*.py` | 生成该章图表的脚本；输出在 `figures/chNN/` |
| `rundata/a1/` | 从 Modal 拉下来并压缩过的运行数据：`runs.csv`（每次运行一行）、`curves/`（loss 曲线）、`rms/`（各层 RMS） |
| `assets/slides/` | 从课程 PDF 渲染出的幻灯片页面（编译时自动生成） |
| `template.typ`、`pandoc.typ` | Typst 排版样式和 pandoc 模板 |
| `tools/` | 拉数据、检查稿件、编译的工具 |

## 引用幻灯片

在正文里写 `![说明](assets/slides/l02_p016.png)` 表示 Lecture 02 第 16 页；写 `qa01_p006.png` 表示第 1 单元测验答案幻灯片第 6 页。检查稿件时会自动把引用到的页面渲染出来。每张图后 3 行之内必须有一行以“来源：”开头。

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
```

## 检查与编译

```sh
uv run python -m book.tools.lint
uv run --group book python -m book.tools.build
```

编译会先运行检查（图片是否存在、是否注明来源、幻灯片页码是否越界），再用 pandoc 转成 Typst，最后生成 PDF。

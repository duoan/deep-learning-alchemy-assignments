# 新书第 0–2 章（A1）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal：** 搭好新书的构建链和数据链，写出第 0–2 章（d8 预备、L01、L02 + A1），编译成 PDF 给用户审阅，然后删除旧书。

**Architecture：** 实验指标先从 Modal volume 拉到本地缓存，再压缩成小体积的 CSV 提交进仓库；作图脚本只读这些 CSV。幻灯片页由正文里的引用自动渲染成 PNG。正文用 Markdown 写，经 pandoc 转成 Typst，再编译成 PDF。

**Tech Stack：** Python 3.10、pandas、matplotlib、pymupdf（已在 dev 组）、pypandoc-binary 与 typst（新增 `book` 依赖组）、Modal CLI（`uv run python -m modal`）。

**Spec：** `docs/superpowers/specs/2026-12-07-alchemy-book-rewrite-design.md`

## Global Constraints

- 正文中文；英文术语首次出现时中英对照；代码注释与 docstring 用英文。
- 每完成一个任务都要通过三项检查：`uv run ruff check .`、`uv run ruff format --check .`、`uv run ty check`，然后提交本地 commit。Commit 信息末尾加 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`。
- 书中每个数字都必须能追溯到三类来源之一：我们的运行（run_name）、课程材料（第几讲第几页）、论文（哪篇、哪张图或表）。每张图下方都要有一行"来源："。
- 书只给用户自己看：幻灯片截图和测验原题可以直接用，但必须注明出处。
- 每一节最多放一两条公式，每条公式都要配白话解释。读者不看幻灯片，也要能读懂。
- 每次向 Modal 提交新的训练任务前，先列出要跑的实验清单、次数和预估费用，**等用户确认后再提交**。H100 按 $3.95/小时估算。
- Modal 一律用 `uv run python -m modal` 调用，因为 `.venv/bin/modal` 的 shebang 指向的旧路径已经不存在。环境是 `main`，存储用 volume `volume-dl_alchemy`。
- `.gitignore` 会忽略所有名为 `data/` 的目录，所以书的数据目录叫 `book/rundata/`。原始 jsonl 缓存放在 `cache/book_runs/`（已被忽略）。
- 旧书在 Task 7 才删除，删之前新书必须已经能编译出 PDF。

## Review Focus

1. **一次运行对应多个 jsonl**：被抢占后续跑的运行会在 `/metrics` 下留下多个文件夹，但它们的 `run_id` 相同。合并时要按 step 去重，保留最后写入的值，曲线不能出现重复点或回跳。（Task 1 有测试）
2. **发散的运行**：loss 出现 NaN/inf，或者没有 `model.pt`。这类运行要保留，标记 `diverged=True`，`final_val_loss` 记为 NaN，作图时画成单独的标记，不能悄悄丢掉。（Task 1、Task 4 有测试）
3. **同名不同 hash 的运行**：例如 `bs32` 有两个 ckpt hash。数据要以 `run_id` 为主键，`run_name` 可以重复。（Task 1 有测试）
4. **中文和公式的渲染**：PDF 里中文不能显示成方块，LaTeX 数学公式要能正常显示。（Task 2 有测试：从 PDF 中能抽出中文文本，页数大于 0）
5. **图或幻灯片引用失效**：正文引用的图片或幻灯片页不存在时，lint 必须报错，不能编译出带空白图的 PDF。（Task 3 有测试）

---

### Task 1：运行数据拉取与汇总

**Files：**
- Create：`book/__init__.py`、`book/tools/__init__.py`、`book/tools/runs.py`
- Create：`book/rundata/a1/runs.csv`、`book/rundata/a1/curves/<run_id>.csv`、`book/rundata/a1/rms/<run_id>.csv`（由脚本生成）
- Test：`tests/test_book_runs.py`

**Interfaces：**
- Produces：
  - `read_metric_records(paths: list[Path]) -> dict[str, list[dict]]`：按 `run_id` 分组；每组按 `metrics["step"]` 去重，后写入的覆盖先写入的，最后按 step 升序排列。
  - `summarize_run(run_id: str, records: list[dict], metadata: dict | None) -> dict`：返回的键固定为 `run_id, run_name, depth, learning_rate, batch_size, weight_decay, warmup_percent, lr_schedule, beta1, beta2, grad_norm, dropout, model_seed, data_seed, deterministic, train_tokens, final_val_loss, min_val_loss, diverged, steps_completed`。如果 `metadata` 为 None，配置字段由 `run_name` 解析得到，解析不出的填 None。
  - `curve_frame(records: list[dict], train_every: int = 10) -> pandas.DataFrame`：列为 `step, train_loss, val_loss, learning_rate`。train_loss 每 `train_every` 步取一次；有 val_loss 的行全部保留。
  - `rms_frame(records: list[dict]) -> pandas.DataFrame`：列为 `step, module, kind, rms`，来自 `logging/rms/<module>/<kind>` 这类键。
  - CLI：`uv run python -m book.tools.runs fetch --volume volume-dl_alchemy --out book/rundata/a1`。先把 `/metrics` 和 `/ckpts/*/metadata.json` 同步到 `cache/book_runs/`（已存在的文件跳过），再写出上面列出的 CSV。

- [ ] **Step 1：写失败测试** `tests/test_book_runs.py`，用临时目录手造 jsonl：
  - `test_resumed_run_is_merged_by_step`：同一个 `run_id` 有两个文件，step 0..5 和 step 3..8，其中 step 3–5 的 train_loss 不同 → 合并后 step 为 0..8 共 9 行，step 3–5 取第二个文件的值。
  - `test_diverged_run_is_kept`：val_loss 中含 NaN → `diverged is True`，`final_val_loss` 是 NaN，这一行仍然存在。
  - `test_same_name_different_run_id`：两个 `run_id` 共用同一个 `run_name` → `summarize_run` 返回两条记录。
  - `test_config_from_run_name_when_no_metadata`：`"model-d8-lr0.009-bs16-tok614M-wd0.3"` → `depth==8, learning_rate==0.009, batch_size==16, weight_decay==0.3`。
  - `test_curve_frame_downsamples_train_keeps_val`：100 步训练、其中 5 步带 val → `train_every=10` 时得到 10 行 train，5 个 val 值全部保留。
- [ ] **Step 2：** 运行 `uv run pytest tests/test_book_runs.py -v`，预期 FAIL（模块不存在）。
- [ ] **Step 3：** 实现 `book/tools/runs.py`。同步数据时通过 subprocess 调用 `uv run python -m modal volume get`；遇到网络错误要打印出失败的路径并以非零退出码退出。
- [ ] **Step 4：** 运行测试，预期 PASS。
- [ ] **Step 5：** 真实拉取：`uv run python -m book.tools.runs fetch --volume volume-dl_alchemy --out book/rundata/a1`。验收条件：`runs.csv` 有 58 行，`du -sh book/rundata/a1` 小于 15MB。
- [ ] **Step 6：** 跑三项检查，然后 commit：`Add run-data fetcher and A1 run summaries for the book`。

### Task 2：PDF 构建链

**Files：**
- Modify：`pyproject.toml`，新增依赖组 `book = ["pypandoc-binary", "typst"]`
- Create：`book/tools/build.py`、`book/template.typ`、`book/book.toml`（书名、章节顺序列表）
- Test：`tests/test_book_build.py`

**Interfaces：**
- Produces：
  - `build_pdf(chapters: list[Path], out_pdf: Path, root: Path) -> Path`：pandoc 读 `markdown+tex_math_dollars+pipe_tables+implicit_figures`，输出 typst，套用 `template.typ`，再用 `typst.compile` 生成 PDF。图片路径相对于 `root` 解析。
  - CLI：`uv run --group book python -m book.tools.build`，按 `book.toml` 的顺序编译到 `book/Deep_Learning_Alchemy_Companion.pdf`。
  - 模板字体：正文 `Noto Serif CJK SC`，若没有则回退到 `Noto Sans CJK SC`；代码用 `Noto Sans Mono CJK SC`。要有目录，章节从新页开始，图题用"图 X.Y"编号。
- [ ] **Step 1：写失败测试** `test_build_renders_chinese_and_math`：临时章节包含一行中文"学习率与批量大小"、公式 `$\eta / B$`，以及一张 1×1 的 PNG → 生成的 PDF 页数 ≥ 1，用 pymupdf 抽出的文本包含"学习率与批量大小"。
- [ ] **Step 2：** 运行 `uv run --group book pytest tests/test_book_build.py -v`，预期 FAIL。
- [ ] **Step 3：** 实现 `build.py` 和 `template.typ`。
- [ ] **Step 4：** 运行测试，预期 PASS。
- [ ] **Step 5：** 跑三项检查，然后 commit：`Add pandoc+typst build pipeline for the companion book`。

### Task 3：幻灯片渲染与书稿 lint

**Files：**
- Create：`book/tools/slides.py`、`book/tools/lint.py`
- Test：`tests/test_book_lint.py`

**Interfaces：**
- 正文引用幻灯片的写法固定为 `![说明](assets/slides/l02_p017.png)`，其中 `l02` 表示 Lecture 02，`p017` 是 1 起算的页码。
- Produces：
  - `slide_refs(markdown: str) -> set[tuple[int, int]]`：返回 (lecture, page) 的集合。
  - `render_slides(refs: set[tuple[int, int]], lectures_root: Path, out_dir: Path, dpi: int = 110) -> list[Path]`：用 pymupdf 渲染；已存在的 PNG 跳过。讲次到 PDF 的映射用 glob `lectures/*/lecture_{NN}_*/lecture_{NN}.pdf`。
  - `lint_chapter(path: Path, root: Path) -> list[str]`：返回错误列表，检查三类问题：图片文件不存在；图片后三行内没有以"来源："开头的行；幻灯片页码超出该 PDF 的页数。
  - CLI：`uv run python -m book.tools.lint`，先渲染所有引用到的幻灯片，再 lint 全部章节；有错误时以非零退出码退出。`build.py` 在编译前也要调用 lint。
- [ ] **Step 1：写失败测试**：
  - `test_slide_refs_parsed`：`"![a](assets/slides/l02_p017.png)"` → `{(2, 17)}`。
  - `test_missing_image_is_error`：引用了不存在的 `figures/x.png` → 错误列表里有一条包含 `figures/x.png`。
  - `test_figure_without_source_is_error`：图片之后三行内没有"来源：" → 报错。
  - `test_page_out_of_range_is_error`：`l02_p999` → 报错，提示 Lecture 02 只有 57 页。
- [ ] **Step 2–4：** 先跑测试确认失败，再实现，然后跑测试确认通过。
- [ ] **Step 5：** 跑三项检查，然后 commit：`Add slide rendering and manuscript lint for the book`。

### Task 4：A1 已有运行的图（P1、P5、P6）

**Files：**
- Create：`book/tools/plotstyle.py`、`book/figures/ch02_a1.py`
- Create（生成物，提交）：`book/figures/ch02/*.png`
- Test：`tests/test_book_figures.py`

**Interfaces：**
- Consumes：Task 1 产出的 `book/rundata/a1/runs.csv`、`curves/`、`rms/`。
- Produces：
  - `apply_style() -> None`：设置 matplotlib 字体为 Noto Sans CJK SC，`axes.unicode_minus=False`，dpi 150。
  - `make_figures(rundata: Path, out_dir: Path) -> list[Path]`：需要生成的图如下（文件名固定）：
    - `lr_sweep.png`：最终 val loss 对 LR，x 轴取 log，发散的运行画成 × 标记。
    - `lr_bs_heatmap.png`：LR × batch size 网格上的最终 val loss。
    - `wd_sweep.png`：weight decay 扫参，按 LR 分组。
    - `warmup_schedule.png`：warmup 和学习率调度（linear、cos、constant、wsd0.2）的完整 loss 曲线对比。
    - `betas_clip.png`：β1、β2、梯度裁剪与默认配置的差值。
    - `curve_anatomy.png`：同一 LR 下不同调度的 loss 曲线叠加，标出 warmup、稳定段、退火段（对应 P5）。
    - `rms_depth.png`：默认 d8 在开始、中段、结尾三个时刻各层激活 RMS 的对比（对应 P6）。
  - CLI：`uv run python -m book.figures.ch02_a1`。
- [ ] **Step 1：写失败测试** `test_make_figures_from_fixture`：手造一份 runs.csv，含 3 个 LR、其中 1 个发散，再配上 curves 和 rms → 7 个文件都生成且大小大于 0；`lr_sweep` 用到的数据里那条发散的运行仍然在（测试读 `make_figures` 同时返回的 dataframe，或检查 `lr_sweep_points.csv`）。
- [ ] **Step 2–4：** 先跑测试确认失败，再实现，然后跑测试确认通过。
- [ ] **Step 5：** 用真实数据生成图，逐张用 Read 打开 PNG 检查：中文没有方块，坐标轴有单位，图例不遮挡曲线。
- [ ] **Step 6：** 跑三项检查，然后 commit：`Add A1 figures from existing runs`。

### Task 5：A1 新实验（P2、P3、P4）——需要用户确认

**Files：**
- Modify：`experiments/a1_basics/p2_scaling_law_reliability.py`（保留 starter 原有的 4 种配置，深度 d4–d9）
- Modify：`experiments/a1_basics/p3_measuring_variation.py`：在 d8 默认配置上跑以下 4 组，每组 3 次：
  - 只改 `model_seed`（取 1/2/3）
  - 只改 `data_seed`（取 1/2/3）
  - 只改非确定性（`deterministic=False`，种子固定）
  - 三者同时改
  - 另外保留原有的 2 个 deterministic reference。
- Modify：`experiments/a1_basics/p4_amplification.py`：保留原有 2 次，再加 1 次 `deterministic=True` 的复跑作为对照。
- Modify：`book/figures/ch02_a1.py`，新增图 `scaling_law.png`、`seed_variation.png`、`amplification.png`。

- [ ] **Step 1：** 列出最终的 RUNS 清单，用 `_completed_model_exists` 的逻辑剔除已有的运行。按每个 d8 运行 12 分钟、d4–d9 按参数量线性缩放、$3.95/小时估算费用。预计约 38 次、约 $25–30。
- [ ] **Step 2：把清单（次数、费用、每个文件新增了什么）发给用户，等用户明确确认。** 不确认就不提交。
- [ ] **Step 3：** 确认后以后台、detached 方式提交：`uv run python -m experiments.a1_basics.p2_scaling_law_reliability` 等。用 Monitor 或后台任务通知等待完成，不要轮询。
- [ ] **Step 4：** 重新运行 Task 1 的 fetch，验收条件：`runs.csv` 行数 = 58 + 新跑成功的次数 + 发散的次数。
- [ ] **Step 5：** 补出 3 张新图，并在 `tests/test_book_figures.py` 中加入 `test_scaling_law_fit_reports_slope`：用合成数据 loss = a·N^-b 拟合，得到的 b 与真值相差小于 1e-6。
- [ ] **Step 6：** 跑三项检查，然后 commit：`Run A1 P2-P4 core experiments and add their figures`。

> Task 5 要等算力，可以和 Task 6 并行：先写第 0、1 章，以及第 2 章的 P1、P5、P6 部分，P2–P4 的小节留到最后补。

### Task 6：写第 0–2 章

**Files：**
- Create：`book/chapters/ch00_model_organism.md`、`book/chapters/ch01_experimental_science.md`、`book/chapters/ch02_basics.md`
- Create：`book/figures/ch01_concepts.py` 及其生成的示意图

**必读来源（逐页读图片，不能只看抽出的文字）：**
- 第 0 章：`README.md`、`MACHINE_LEARNING.md`、`lectures/a1_basics/a1_basics.pdf` 中关于 d8 的部分、`lectures/a1_basics/supplementary/llms_101_handout.pdf`。
- 第 1 章：`lectures/a1_basics/lecture_01_introduction/lecture_01.pdf`（64 页）。
- 第 2 章：`lecture_02.pdf`（57 页）；`lecture_02_basics/papers/` 下的 4 篇论文（Step Law、Kaplan Scaling Laws、Nondeterminism and Instability、Fantastic Optimizers）；`a1_basics.pdf`；`quizzes/basics_prediction_quiz.pdf` 和 `basics_answer_slides.pdf`。

**每章结构**（第 0 章例外：它没有对应讲次和测验，只讲 d8 本身和"怎么跑一次实验"）：开场现象 → 直觉与机制 → 关键论文 → 作业实验（只在第 2 章）→ 测验与解析 → 本章小结。

- [ ] **Step 1：** 读完上面列出的来源，为每章写出节标题和每节的一句话要点，作为大纲放在各章文件顶部的 HTML 注释里。
- [ ] **Step 2：** 写第 0 章。内容包括 d8 的每个组件（RMSNorm、RoPE、QK-norm、SwiGLU），每个组件用一句话讲清它是做什么的；默认训练配方表；一次运行的生命周期（配置 → 启动 → 指标 → checkpoint）；读 loss 曲线的入门。
- [ ] **Step 3：** 写第 1 章（L01）。
- [ ] **Step 4：** 写第 2 章（L02 + A1）。作业部分按 P1–P6 排列，每题按"问题 → 改了什么 → 图 → 解读 → 与论文或课程是否一致"来写。P7 改写成"读者自己出一道预测题"的练习。测验题逐题附上我们的解析，并注明来源。
- [ ] **Step 5：** 运行 `uv run python -m book.tools.lint`，没有错误后再运行 `uv run --group book python -m book.tools.build`。
- [ ] **Step 6：** 用 Read 逐页看生成的 PDF，检查四点：公式和解释的比例是否合理、图文是否对应、每张图是否注明了来源、有没有用到前面没介绍过的概念。有问题就改，改完再编译。
- [ ] **Step 7：** commit：`Write chapters 0-2 of the companion book`。

### Task 7：删除旧书并交付

**Files：**
- Delete：`book/Deep_Learning_Training_Science_Complete.pdf`、`book/dl_training_science/`、`book/dl_training_science_labs/`
- Create：`book/README.md`，内容包括：怎么拉数据、怎么出图、怎么编译、目录结构。

- [ ] **Step 1：** 先用 `grep -rn "dl_training_science" --include=*.py --include=*.md --include=*.toml .` 确认除了旧书目录本身，没有其他文件引用它。
- [ ] **Step 2：** 删除旧书，写 `book/README.md`，重新编译。
- [ ] **Step 3：** 跑三项检查，运行 `uv run pytest tests/test_book_*.py -v`，全部通过。
- [ ] **Step 4：** commit：`Replace old training-science book with the lecture-aligned companion`。
- [ ] **Step 5：** 把 PDF 发给用户审阅（SendUserFile），说明哪些小节在等 Task 5 的实验结果，并请用户确认语气、深浅和图的密度后再写第 3 章。

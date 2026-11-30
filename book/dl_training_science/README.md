# 《深度学习训练机制与实验科学》完整源码

本包包含四卷独立中文研究教材、合订本及训练稳定性专题的可编辑正文、排版源文件、图形、CPU 实验与结果。研究起点包括 Stanford CS312 *Deep Learning Alchemy* 2026 年秋季课程、原始论文和用户提供的初稿；全文经过重新组织、推导、举例与数值核验。原版资料核验日期为 2026 年 11 月 23 日；第一卷第 13 章及补充资料核验于 2026 年 11 月 24 日，第 14 章异常样本专题及新增资料核验于 2026 年 11 月 25 日。

本版合订本为274页，四卷共49章，正文合计157,556汉字，含142道分卷练习与5道跨卷综合练习，全部附解析；25幅数值图由随书程序生成。四份分卷分别为118、48、52和49页。合订本提供438个书签及统一编号的121条参考文献，详细执行记录和结构检查见 `verification/`。训练稳定性专题独立册为43页，包含第13至15章，共35节、24,397汉字，引用33项来源；全书审稿报告为9页。

## 本次修订：四卷专家视角审稿与真实更新诊断

本轮于2026年11月25日逐章审阅原四卷48章，将24条具体发现直接落实到正文、习题、参考表和全书索引。主要修订包括：输出头投影统计的Softmax共同平移自由度；Lanczos停止条件的尺度与Ritz下界解释；标量RMSProp中心流的损失变化条件；注意力mask、缓存和递归状态的执行语义；事件预测的目标权重、有效分母与标签成熟；平均模型缓冲区、区块重采样条件与多重比较控制。24条意见包含需要纠正的诊断解释和应补齐的条件，不应全部计为公式错误。

第一卷新增第15章“从有限梯度到真实更新”，区分目标梯度、存储梯度、建议位移、最终参数差与函数变化。它以可手算反例说明BF16如何反复吞掉小位移、梯度为None与零为何不同、参数对象如何与优化器失配，以及裁剪和分布式归约为什么不能交换顺序。诊断证据按定义、计算不变量、条件性机制及尚未区分的候选分层，不用训练曲线相关性替代因果定位。

`review/Expert_Review_Report.pdf`与同名Markdown概括重点；三份分项审稿报告、发现JSON、独立版与合订本视觉核验记录保留实际覆盖和定位。`verification/expert_review_arithmetic.json`记录19项闭式或精确舍入算术核对，`expert_review_preserved_assets.json`记录45个原研究资产的逐字节一致性。本轮未重跑原8个实验入口，未新增模型训练、随机模拟或超参数扫描。

## 本次增补：异常样本如何累积成训练故障

第一卷新增第14章，直接回答“少量分布异常样本出现几次以后，为什么连普通样本也开始坏掉”。本章从标签全部正确的凸线性回归反例出发，推导罕见高曲率更新与普通步骤恢复之间的竞争；区分平均稳定、典型路径稳定和均方稳定；再展开慢变量跨界、Adam 矩与尾迹、逐统计单位的影响上界、Huber 的作用范围，以及完整状态的提交与恢复。

本章明确区分数据错误与属于目标分布的合法尾部，并保留真实 minibatch 聚合、batch 耦合、跨时间 hidden state、梯度累积和 DDP 有效计数的条件。两组解析反例与 Adam 孤立脉冲模型给出可手算的数字，不以训练模拟或超参数扫描替代机制解释。`verification/anomaly_analytic_checks.json` 保存闭式算术核验；数学与诊断审阅和版面证据分别记录。

此前的第13章从更新方程、完整状态和计算图推导训练数轮后失稳的原因。独立册 `pdf/Training_Stability_First_Principles.pdf` 现在完整包含第13至15章。唯一编辑源是 `vol1/manuscript.md` 中的这三章，构建脚本自动提取专题，并同步生成卷一与合订本。

原版八个 CPU 实验入口与执行记录保留其原始证据范围。本次对其脚本哈希作一致性核对，新增核验属于闭式公式的算术检查，不计为新的训练实验。

## 从哪里开始

直接阅读 `pdf/Deep_Learning_Training_Science_Complete.pdf` 可获得带统一目录、卷次页、跨卷综合练习和参考文献的完整版本。四份分卷 PDF 也在 `pdf/` 中，适合独立阅读。需要修改正文时，编辑 `vol1/` 至 `vol4/` 下的 `manuscript.md`；需要修改全书导读、记号和综合练习时，编辑 `shared/` 下对应的 Markdown。

| 路径 | 内容 |
|---|---|
| `vol1/` | 优化动力学与训练效率；正文、参考资料与四个 CPU 实验脚本 |
| `vol2/` | 非线性损失几何与训练轨迹；正文、参考资料与曲率、河谷、非线性迭代实验 |
| `vol3/` | 信号传播、时间记忆与可用容量；正文、参考资料与传播、记忆、投影实验 |
| `vol4/` | 泛化、数据效率与目标变化；正文、参考资料与有限数据、集成、RL、依赖评估实验 |
| `shared/` | 全书导读、统一记号、跨卷练习、研究索引与综合算例 |
| `pdf/` | 四卷 PDF、合订本 PDF 和稳定性专题 PDF |
| `build/vol1/` 至 `build/vol4/` | 各卷已解析引用和图形路径的 Markdown、完整 TeX、封面与排版设定 |
| `build/complete/` | 合订本的对应排版源文件 |
| `build/stability/` | 第13至15章独立专题的对应排版源文件 |
| `review/` | 本轮审稿报告PDF与Markdown、逐项意见、修改位置和视觉核验记录 |
| `build/review/` | 审稿报告的已解析Markdown、TeX和参考表 |
| `rebuild_book.py` | 重新生成目录、引用、TeX 和 PDF |
| `verify_experiments.py` | 依次执行全部随书实验，保留各脚本日志并汇总执行结果 |
| `requirements.txt` | 本次实验使用的数值库版本 |
| `verification/` | 编写时的数值执行记录、PDF 结构检查与全书统计 |
| `tools/inspect_pdf.py` | 可选的整本 PDF 渲染与布局检查工具 |
| `tools/update_revision_metadata.py` | 对已编译版本核对正文、书目、PDF、链接、统计及保留实验记录 |
| `tools/build_review_report.py` | 由审稿Markdown和四卷书目生成审稿报告PDF |
| `tools/verify_review_arithmetic.py` | 仅用标准库核验本轮闭式算术与精确舍入反例 |

## 阅读结构

第一卷研究更新如何作用于参数：有限步随机优化、batch、相关噪声、动量、尺度几何、衰减、宽深参数化和矩阵更新。第二卷将固定局部模型扩展到随参数改变的损失几何，研究对称性、平均轨迹、非线性稳定性与曲率测量。第三卷研究架构怎样传递信号、维持记忆并实现可用容量。第四卷讨论有限数据、未来评价和策略目标，强化学习作为单独部分从轨迹分布重新推导。

合订本在四卷之外增加统一导读、记号地图、五个跨卷综合练习和按训练现象组织的研究索引。已列出的练习均附有解析；新增第13至15章使用完整推导和已解手算例组织故障诊断。公式的条件、文献结果、已运行的合成实验和待验证的迁移假设在正文中分别说明。

## 运行全部数值实验

实验使用 Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0、Matplotlib 3.10.8。建议在独立虚拟环境中安装依赖。以下命令在本包根目录执行：

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 的激活命令为：.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python verify_experiments.py
```

脚本也可通过绝对路径从其他工作目录启动。它会自动定位本包，使用当前 Python 解释器，并为这类小型 CPU 矩阵运算设置单线程 BLAS。这个设置用于避免线程调度开销，不构成真实训练的硬件性能结论。

全部实验包括八个入口：

| 入口名 | 主要核验对象 |
|---|---|
| `v1_nqm` | 有限步二次递推、Monte Carlo、动量、相关采样与预处理 |
| `v1_decay` | 尺度恒等式、范数交叉项、相关更新、日程滞后与 Hyperball 角位移 |
| `v1_matrix` | 合成 MLP 梯度、宽度坐标、矩阵最速下降与多项式迭代 |
| `v1_transfer` | 均值漂移、有效 batch、重要性加权和预算手算 |
| `v2_geometry` | 排列对称、矩阵谱、带噪河谷、真实非线性 GD、动量稳定区与谱探针 |
| `v3_structure` | 平均场、残差相关、双随机映射、Delta/GDN 记忆、帐篷复合、输出投影与门控 |
| `v4_generalization_rl` | 有限数据回归、概率集成、校准反例、精确策略梯度、PPO/V-trace 与区块重采样 |
| `integrated_examples` | 跨卷练习中的参数尺度、平均对象、预算、漂移跟踪与模型选择算例 |

只运行一部分时，例如：

```bash
python verify_experiments.py --only v2_geometry
python verify_experiments.py --only v4_generalization_rl integrated_examples
```

每个实验根据脚本自身位置写入结果。重跑会覆盖同名 JSON 和图形；若希望保留交付时的结果，请先复制一份源码包。脚本使用固定随机种子，但数值库、BLAS 和平台差异仍可能影响浮点末位。随机模拟应按其标准误或指定容差解释，不能要求每个样本均值与理论期望完全相同。

执行报告中的耗时只记录这些脚本在当前机器运行多久，并非训练算法速度比较。正文中的假设成本手算也不会因此变成硬件实测。数值脚本验证了明确构造中的代数、机制和估计量；真实 Transformer、GPU 训练、金融回测或临床系统的结论需要相应任务证据。

## 从 Markdown 重建所有 PDF

排版需要 Pandoc、带 XeLaTeX 的 TeX Live，以及以下字体：

- Noto Serif CJK SC
- Noto Sans CJK SC
- DejaVu Sans Mono
- Latin Modern Math

完整 TeX Live 安装通常最省事。精简安装需要文档使用的 `fontspec`、`unicode-math`、`titlesec`、`fancyhdr`、`caption`、`fvextra`、`longtable`、`booktabs`、`hyperref`、`needspace`、`placeins` 等宏包。PDF 重建脚本本身只使用 Python 标准库；不重跑数值实验时，无需先安装 NumPy 等数值包。

```bash
python rebuild_book.py
```

脚本先读取各卷的原始 Markdown 和 `references.json`，将来源键转换成可跳转编号，重写图形相对路径并生成统一封面；随后调用 Pandoc 生成完整 TeX，再连续执行三遍 XeLaTeX 更新目录与链接。生成的阅读文件写入 `pdf/`，排版中间文件写入 `build/`。

只重建一卷或合订本：

```bash
python rebuild_book.py --target 1
python rebuild_book.py --target 2
python rebuild_book.py --target 3
python rebuild_book.py --target 4
python rebuild_book.py --target complete
python rebuild_book.py --target stability
```

默认 `all` 重建四卷与合订本，独立专题使用 `--target stability` 单独构建。只生成 Markdown 和 TeX，而暂不运行 XeLaTeX：

```bash
python rebuild_book.py --target complete --prepare-only
```

审稿报告及本轮闭式算术可分别重建，均不执行原实验入口：

```bash
python tools/build_review_report.py
python tools/verify_review_arithmetic.py
```

可通过 `--pandoc` 和 `--xelatex` 指定可执行文件路径。完整编译日志会保存为各 `build/` 目录中的 `build-pandoc.log` 和 `build-pass1.log` 至 `build-pass3.log`；出现错误时脚本停止并显示日志末尾。交付压缩包省略了临时缓存和冗余编译日志，重建时会重新生成。

引用键如 `[V2EOS]` 保存在可编辑正文中，对应同卷 `references.json` 的条目。合订本采用统一编号；分卷独立编号，因此同一来源在不同 PDF 中编号可能不同，链接均指向该文档中的相应条目。参考文献编号由生成顺序决定，不需要手工维护。

长期修改应作用于 `volN/manuscript.md`、`shared/` 和 `rebuild_book.py` 中的统一排版设定。直接修改 `build/` 里的 TeX 会在下一次完整重建时被覆盖。若只想立即编译已有 TeX，可进入对应的 `build/volN/` 或 `build/complete/`，执行三遍：

```bash
xelatex -interaction=nonstopmode -halt-on-error manuscript.tex
```

保留整个目录结构很重要。TeX 虽然包含完整正文与格式，但仍通过相对路径引用 `volN/research/figures/` 中的图片；只复制一个 TeX 文件会丢失图形。

## 修改实验后怎样维护正文

图形与 JSON 由脚本自动更新，正文表格与解释则不会自动改写。如果改变噪声、维度、步长、数据规模或随机种子，应同步核对正文数字、图注、假设和习题答案，再重建 PDF。不要只替换一幅新图而保留旧排名的解释。

建议保留三种检查：解析推导与独立数值计算是否相符；代码、图形和正文是否描述同一个对象；真实观测是否支持给出的结论范围。书中的一些反例本来就是用来展示经验排名会改变，因此验证成功不等于所有方法都满足某个预设顺序。

## 可选的布局检查

`tools/inspect_pdf.py` 需要额外安装 PyMuPDF 和 Pillow。它逐页渲染 PNG、制作联系表，并检查空白文本页、页面外文本框、替代字符、目录书签和链接。示例：

```bash
python -m pip install pymupdf pillow
python tools/inspect_pdf.py pdf/Deep_Learning_Training_Science_Complete.pdf qa/complete
```

该脚本不能证明公式或内容正确。联系表用于定位分页问题，公式密集处、长表格、代码块与图形仍应打开整页检查。更换字体、Pandoc 或 TeX 版本后，换行与分页可能改变，需重新审查布局。

## 更新已编译版本的元数据

新增的元数据工具需要 PyMuPDF，只检查已经编译的产物，不执行训练实验，也不代替人工审阅版面。默认只读预览；确认结果后加 `--write` 保存统计和结构记录：

```bash
python tools/update_revision_metadata.py \
  --revision-date 2026-11-25 \
  --revision-topic '四卷专家审稿修订与第15章真实更新诊断' \
  --targets 1 2 3 4 complete stability --chapters 13 14 15
```

若已用布局检查工具生成六份 `checks.json`，可用 `--qa-root` 指向包含 `vol1/`至`vol4/`、`complete/`和`stability/` 的渲染目录，以确认检查对应当前 PDF。元数据工具会要求当前构建日志与 PDF 一致；压缩包中保留的正文可先按上述命令重新编译，再更新统计。审稿报告的独立PDF结构与视觉核验记录另存于 `verification/pdf/` 和 `review/`。

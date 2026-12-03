# 深度学习训练科学 · Colab 实战

从第一性原理出发，练习预测、故障注入、内部状态观测、反事实回放与修复。

**49 个章节 Notebook · 364 个逐节学习任务 · 1 个真实 PyTorch 排障专题。**

[打开 Colab 总入口](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/00_start_here.ipynb) · [直接进入 PyTorch 专题](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/X01_pytorch_training_forensics.ipynb) · [逐节覆盖清单](docs/coverage.csv) · [执行核验与范围](docs/verification.md)

这是四卷中文研究教材的独立配套材料，参考 [Stanford CS312 Deep Learning Alchemy](https://deep-learning-alchemy.github.io/) 与原始论文、框架文档。它与仓库原有课程练习并列放置；不是斯坦福官方作业或官方答案。

## 怎么开始

1. 点击上面的 Colab 总入口，从表中选择一个实验。
2. 保存一份自己的 Notebook 副本，使用 CPU 运行时即可。
3. 先写预测，再按顺序运行；修改 `INTERVENTION` 中的一个参数，比较基线和干预。
4. 按各节任务记录观测、因果解释和失效条件，完成后展开参考答案。

每份 Notebook 都嵌入了完整实验实现，并保留参考输出；无需克隆仓库或下载数据。标准科学计算依赖缺失时，准备单元会安装所需包。预测和学习记录单元可编辑；展开“自包含实验实现”即可修改具体更新方程。

## 三条学习路线

|你要解决的问题|建议顺序|最后应能交付什么|
|---|---|---|
|训练几轮后开始飘|V1-02 → V1-04 → V1-13 → V1-14 → V1-15 → X01|从最早失效的不变量，到状态变化、修复和回放证据的完整记录|
|单股、多周期、非平稳事件研究|V1-03 → V1-11 → V3-12 → V4-06 → V4-07 → V4-12|标签成熟、时间切分、损失分母、配对评估与冻结验收规则|
|理解现代训练机制|卷一基础 → 卷二几何与谱 → 卷三结构传播 → 卷四泛化与决策|能推导机制假设、设计对照并判断结论的适用范围|

## 每章的学习闭环

每章包含原理速读、预测题、可修改的实验参数、基线与单变量干预、独立数值检查、图表、逐节操作、独立复算、学习记录及参考答案。完整源码可以直接阅读和修改。

364 个任务与原书二级小节一一对应。它们分为机制核验、故障反例、迁移设计和推导复盘，具体层级记录在覆盖表中。训练成本、真实市场表现与大模型结论，需要相应系统和数据上的后续测量。

## 四卷目录

|卷|主题|章节 Notebook|逐节任务|
|---|---|---:|---:|
|一|优化动力学与训练排障|15|141|
|二|损失几何、中心流与谱诊断|10|73|
|三|结构、传播与序列学习|12|77|
|四|泛化、时序评估与决策学习|12|73|


## 第1卷 · 优化动力学与训练排障

|实验|主题|逐节任务|建议学习时间|运行入口|
|---|---|---:|---:|---|
|[V1-01](notebooks/V1_01.ipynb)|先决定用哪一只时钟比较训练|7|45 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_01.ipynb)|
|[V1-02](notebooks/V1_02.ipynb)|均值已经收敛，风险为什么仍非零|8|60 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_02.ipynb)|
|[V1-03](notebooks/V1_03.ipynb)|一批事件到底有多少独立信息|10|60 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_03.ipynb)|
|[V1-04](notebooks/V1_04.ipynb)|给动量和预处理写清更新方程|10|60 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_04.ipynb)|
|[V1-05](notebooks/V1_05.ipynb)|半径、方向与AdamW交叉项|8|60 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_05.ipynb)|
|[V1-06](notebooks/V1_06.ipynb)|衰减和记忆应该按什么时间计数|8|60 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_06.ipynb)|
|[V1-07](notebooks/V1_07.ipynb)|坐标一致性不等于宽度迁移成功|11|75 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_07.ipynb)|
|[V1-08](notebooks/V1_08.ipynb)|深度是有序的乘积|7|60 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_08.ipynb)|
|[V1-09](notebooks/V1_09.ipynb)|Muon究竟改变了哪一种矩阵几何|12|75 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_09.ipynb)|
|[V1-10](notebooks/V1_10.ipynb)|从范数日志走到能区分原因的观测|9|60 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_10.ipynb)|
|[V1-11](notebooks/V1_11.ipynb)|非平稳事件标签与采样时钟|10|75 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_11.ipynb)|
|[V1-12](notebooks/V1_12.ipynb)|复现的是完整状态和计算协议|6|60 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_12.ipynb)|
|[V1-13](notebooks/V1_13.ipynb)|为什么训练几轮以后才失稳|14|100 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_13.ipynb)|
|[V1-14](notebooks/V1_14.ipynb)|几次罕见冲击如何累积成故障|13|110 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_14.ipynb)|
|[V1-15](notebooks/V1_15.ipynb)|有限梯度是否真的写进了模型|8|90 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V1_15.ipynb)|

## 第2卷 · 损失几何、中心流与谱诊断

|实验|主题|逐节任务|建议学习时间|运行入口|
|---|---|---:|---:|---|
|[V2-01](notebooks/V2_01.ipynb)|同函数端点能否直接平均|6|50 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V2_01.ipynb)|
|[V2-02](notebooks/V2_02.ipynb)|负曲率、逃离时间与矩阵结构|6|55 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V2_02.ipynb)|
|[V2-03](notebooks/V2_03.ipynb)|拆开山壁噪声与河道进展|7|45 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V2_03.ipynb)|
|[V2-04](notebooks/V2_04.ipynb)|冷却与参数平均的代价|7|55 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V2_04.ipynb)|
|[V2-05](notebooks/V2_05.ipynb)|从真实梯度走到非线性二周期|7|65 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V2_05.ipynb)|
|[V2-06](notebooks/V2_06.ipynb)|给动量阈值标上更新约定|7|60 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V2_06.ipynb)|
|[V2-07](notebooks/V2_07.ipynb)|中心流的投影与动态边界|9|70 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V2_07.ipynb)|
|[V2-08](notebooks/V2_08.ipynb)|SAM看见的是哪一个邻域|7|55 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V2_08.ipynb)|
|[V2-09](notebooks/V2_09.ipynb)|把谱探针接到可校准的算子|9|75 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V2_09.ipynb)|
|[V2-10](notebooks/V2_10.ipynb)|一次能推翻自己的分叉研究|8|75 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V2_10.ipynb)|

## 第3卷 · 结构、传播与序列学习

|实验|主题|逐节任务|建议学习时间|运行入口|
|---|---|---:|---:|---|
|[V3-01](notebooks/V3_01.ipynb)|同一个函数的三条传播路径|5|45 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V3_01.ipynb)|
|[V3-02](notebooks/V3_02.ipynb)|从条件二阶矩走到有限宽网络|5|50 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V3_02.ipynb)|
|[V3-03](notebooks/V3_03.ipynb)|相关性固定点与谱的反例|5|55 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V3_03.ipynb)|
|[V3-04](notebooks/V3_04.ipynb)|残差块的完整导数|6|65 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V3_04.ipynb)|
|[V3-05](notebooks/V3_05.ipynb)|流间混合与方向丢失|6|50 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V3_05.ipynb)|
|[V3-06](notebooks/V3_06.ipynb)|从缓存错位到输出门|7|60 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V3_06.ipynb)|
|[V3-07](notebooks/V3_07.ipynb)|关联记忆的写入、受迫项与边界|8|75 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V3_07.ipynb)|
|[V3-08](notebooks/V3_08.ipynb)|显式构造、参数扰动与拟合|6|55 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V3_08.ipynb)|
|[V3-09](notebooks/V3_09.ipynb)|输出梯度的规范与几何|7|65 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V3_09.ipynb)|
|[V3-10](notebooks/V3_10.ipynb)|共享、解绑与专家派发账本|7|70 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V3_10.ipynb)|
|[V3-11](notebooks/V3_11.ipynb)|序列复合、学习捷径与长度外推|7|65 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V3_11.ipynb)|
|[V3-12](notebooks/V3_12.ipynb)|不规则事件的多时域预测|8|85 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V3_12.ipynb)|

## 第4卷 · 泛化、时序评估与决策学习

|实验|主题|逐节任务|建议学习时间|运行入口|
|---|---|---:|---:|---|
|[V4-01](notebooks/V4_01.ipynb)|一份数据可以重复几次|5|50 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V4_01.ipynb)|
|[V4-02](notebooks/V4_02.ipynb)|重复训练的两只时钟|6|60 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V4_02.ipynb)|
|[V4-03](notebooks/V4_03.ipynb)|衰减、权重平均与推理缓冲区|6|55 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V4_03.ipynb)|
|[V4-04](notebooks/V4_04.ipynb)|概率平均究竟保证什么|6|55 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V4_04.ipynb)|
|[V4-05](notebooks/V4_05.ipynb)|迁移提供的是怎样的先验|6|50 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V4_05.ipynb)|
|[V4-06](notebooks/V4_06.ipynb)|一只股票的两个时钟与三个分母|6|90 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V4_06.ipynb)|
|[V4-07](notebooks/V4_07.ipynb)|同一批观察上的配对推断|6|85 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V4_07.ipynb)|
|[V4-08](notebooks/V4_08.ipynb)|用四条轨迹检查策略梯度|6|60 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V4_08.ipynb)|
|[V4-09](notebooks/V4_09.ipynb)|价值误差和稀有动作怎样引入偏差|7|65 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V4_09.ipynb)|
|[V4-10](notebooks/V4_10.ipynb)|价值目标、代理目标与策略快照|6|75 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V4_10.ipynb)|
|[V4-11](notebooks/V4_11.ipynb)|高代理分数与低真实效用|6|55 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V4_11.ipynb)|
|[V4-12](notebooks/V4_12.ipynb)|看完结果以前写下验收规则|7|75 分钟|[在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/V4_12.ipynb)|

## X01 · 真实 PyTorch 训练排障

[Notebook](notebooks/X01_pytorch_training_forensics.ipynb) · [在 Colab 打开](https://colab.research.google.com/github/duoan/deep-learning-alchemy-assignments/blob/main/training-science-labs/notebooks/X01_pytorch_training_forensics.ipynb) · [可读训练源码](framework/pytorch_forensics.py)

实际使用 `nn.Module`、自动微分、SGD、AdamW、BatchNorm 和 Dropout，完成四组操作：

- 随合法高杠杆样本进入经验池，测量曲率变化、定位首次失稳更新，并用曲率约束步长修复。
- 从同一检查点回放八次更新，分别省略优化器历史或错开随机状态，定位首次分歧。
- 对比 `grad=None`、显式零梯度和替换参数对象后的真实位移。
- 在 CPU 张量上观察 BF16 逐次舍入与 FP32 主参数累计的区别。

两条修复对照保留相同的合法尾部样本。实验数据全部按公开写出的规则合成。

## 本地运行与重建

```bash
cd training-science-labs
python -m pip install -r requirements.txt
python run_labs.py --lab V1-14 --seed 0
python run_labs.py --lab V1-14 --seed 0 --set shock_gap=6 --out runs/gap6
python run_labs.py --all --out runs/reference
```

每次运行保存 `result.json`、图以及该章需要的轨迹文件。`--set` 拒绝未知参数；每章支持的键和范围可在实现中查看。不同条件建议分别指定输出目录。

要执行真实 PyTorch 专题，需要安装与设备匹配的 PyTorch。CPU 环境可以使用官方 CPU wheel 源，然后调用 `framework.pytorch_forensics.run(1, 0, Path("runs/X01"))`。Notebook 内已给出完整入口。

重建 Notebook：

```bash
python -m pip install -r requirements-authoring.txt
python build_notebooks.py
python build_framework_notebook.py
uv run ruff check --fix notebooks
uv run ruff format notebooks
python build_index.py
python execute_notebooks.py
```

在 `dl-alchemy` 工作区内，Ruff 使用项目锁定的版本和规则整理生成的代码。
`execute_notebooks.py` 为每份文件启动独立 Python 进程，使用 IPython 按序执行代码并保存真实富输出。需要先具备 X01 使用的 PyTorch。完整验证记录见 [docs/notebook_validation.json](docs/notebook_validation.json)。

## 证据与复现

49 个主实验使用 NumPy/SciPy/Matplotlib 的小型 CPU 模型，X01 使用真实 PyTorch CPU 训练。Notebook 的参考输出来自本地逐单元执行；托管 Colab 云端、GPU、DDP 与真实行情表现没有包含在这次验证中。

研究判断依据每个实验写明的模型条件和验收关系。宽度初始化检查、谱探针、存在性反例、统计模拟各自回答不同的问题；一次曲线排名不足以建立普遍训练配方。

- [可复现协议](docs/reproducibility.md)
- [源文件与 Notebook 哈希](docs/source_manifest.json)
- [全部章节与任务映射](docs/coverage.json)
- [逐章原始资料](docs/chapter_references.json)
- [参考运行结果](docs/reference_results.json)

所有教学内容为中文；科学图中的轴名采用英文，以便标准运行环境直接显示。学习时长是建议投入，不是程序运行时间或设备性能数据。

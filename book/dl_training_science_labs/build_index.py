#!/usr/bin/env python3
"""Build the book-wide GitHub/Colab index from the notebook inventory."""
from pathlib import Path
import hashlib
import json
import nbformat as nbf
from build_notebooks import ROOT, VOLUMES, REPOSITORY, PREFIX, BRANCH, colab, md, code


def table(items,absolute=False):
    lines=["|实验|主题|逐节任务|建议学习时间|运行入口|","|---|---|---:|---:|---|"]
    for item in items:
        target=(f"https://github.com/{REPOSITORY}/blob/{BRANCH}/{PREFIX}/notebooks/{item['file']}" if absolute
                else f"notebooks/{item['file']}")
        lines.append(f"|[{item['lab_id']}]({target})|{item['title']}|{item['tasks']}|{item['minutes']} 分钟|[在 Colab 打开]({item['colab']})|")
    return "\n".join(lines)


def main():
    index=json.loads((ROOT/"docs/notebook_index.json").read_text())
    count=sum(x["tasks"] for x in index)
    assert len(index)==49 and count==364
    opening=f'''# 深度学习训练科学 · Colab 实战

从第一性原理出发，练习预测、故障注入、内部状态观测、反事实回放与修复。

**49 个章节 Notebook · 364 个逐节学习任务 · 1 个真实 PyTorch 排障专题。**

[打开 Colab 总入口]({colab("00_start_here.ipynb")}) · [直接进入 PyTorch 专题]({colab("X01_pytorch_training_forensics.ipynb")}) · [逐节覆盖清单](docs/coverage.csv) · [执行核验与范围](docs/verification.md)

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
'''
    chapters=[]
    for v,title in VOLUMES.items():
        rows=[x for x in index if x["lab_id"].startswith(f"V{v}-")]
        chapters.append(f"## 第{v}卷 · {title}\n\n"+table(rows))
    closing=f'''## X01 · 真实 PyTorch 训练排障

[Notebook](notebooks/X01_pytorch_training_forensics.ipynb) · [在 Colab 打开]({colab("X01_pytorch_training_forensics.ipynb")}) · [可读训练源码](framework/pytorch_forensics.py)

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
python build_index.py
python execute_notebooks.py
```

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
'''
    (ROOT/"README.md").write_text(opening+"\n\n"+"\n\n".join(chapters)+"\n\n"+closing)
    cells=[md(f'''# 深度学习训练科学 · 从这里开始

**49 章、364 个逐节任务，以及一份真实 PyTorch 排障专题。**

每个链接会打开一份独立 Notebook。完整代码、基线与干预、图、练习及答案都在同一文件中。

**使用方法：** 保存自己的副本 → 写预测 → 选择 CPU → 按顺序运行 → 改一个变量 → 保存学习记录。

[GitHub 索引与源码](https://github.com/{REPOSITORY}/tree/{BRANCH}/{PREFIX})

## 先解决你最关心的问题

|目标|直接打开|
|---|---|
|理解延迟失稳的状态链|[V1-13]({colab("V1_13.ipynb")})|
|几次异常样本如何积累成故障|[V1-14]({colab("V1_14.ipynb")})|
|有限梯度为何没有形成实际更新|[V1-15]({colab("V1_15.ipynb")})|
|动手排查真实PyTorch训练|[X01]({colab("X01_pytorch_training_forensics.ipynb")})|
|单股多周期标签与损失分母|[V4-06]({colab("V4_06.ipynb")})|

先读机制，再在同一数据和状态上做反事实。合法罕见市场事件的保留与数据质量判断是不同的研究决定。
''')]
    for v,title in VOLUMES.items():cells.append(md(f"## 第{v}卷 · {title}\n\n"+table([x for x in index if x['lab_id'].startswith(f'V{v}-')],True)))
    cells += [md(f"## 真实框架专题\n\n[X01：真实 PyTorch 训练排障]({colab('X01_pytorch_training_forensics.ipynb')})\n\n"
        "49章机制实验都可在CPU运行。X01同样使用CPU，包含真实自动微分和优化器训练。每项都写明证据边界。"),
        code('print("请选择上方章节链接。每章先写预测，再运行基线与单变量干预。")')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python"},"colab":{"name":"00 全书实验入口","provenance":[],"toc_visible":True},
        "training_science":{"lab_id":"index","chapter_notebooks":49,"section_tasks":364}})
    for i,c in enumerate(nb.cells):c['id']=hashlib.sha256(f"index-{i}".encode()).hexdigest()[:12]
    nbf.validate(nb);nbf.write(nb,ROOT/'notebooks/00_start_here.ipynb')
    print("Built GitHub README and Colab index")


if __name__=="__main__":main()

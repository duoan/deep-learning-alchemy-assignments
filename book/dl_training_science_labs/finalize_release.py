#!/usr/bin/env python3
"""Audit the deliverable and write reproducibility records before publication."""

from __future__ import annotations

import ast
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import matplotlib
import nbformat
import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    validation = json.loads((ROOT / "docs/notebook_validation.json").read_text())
    expected = json.loads((ROOT / "docs/source_chapters.json").read_text())
    coverage = json.loads((ROOT / "docs/coverage.json").read_text())
    assert len(coverage) == 364
    assert len({x["task_id"] for x in coverage}) == 364
    for v in range(1, 5):
        rows = [x for x in coverage if x["volume"] == v]
        assert [(x["chapter"], x["section"]) for x in rows] == [
            (c["number"], s) for c in expected[str(v)] for s in c["sections"]
        ]
        for row in rows:
            assert all(
                row[key].strip() for key in ["action", "observable", "acceptance"]
            )
            assert row["evidence_level"] in {
                "mechanism",
                "failure",
                "transfer_design",
                "reflection",
            }
    paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(paths) == 51 and validation["notebook_count"] == 51
    records = {x["file"]: x for x in validation["results"]}
    cell_count = 0
    images = 0
    for path in paths:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        assert sha(path) == records[path.name]["notebook_sha256"], path.name
        for c in nb.cells:
            if c.cell_type == "code":
                ast.parse(c.source)
                assert c.execution_count is not None, (path.name, c.id)
                assert all(o.output_type != "error" for o in c.outputs)
                images += sum("image/png" in o.get("data", {}) for o in c.outputs)
                cell_count += 1
        metadata = nb.metadata["training_science"]
        if path.name.startswith("V"):
            module = ROOT / f"experiments/volume{metadata['volume']}.py"
            assert metadata["source_sha256"] == sha(module)
        elif path.name.startswith("X01"):
            assert metadata["source_sha256"] == sha(
                ROOT / "framework/pytorch_forensics.py"
            )
        assert records[path.name]["passed"]
    assert cell_count == 541 and images == 100
    all_results = []
    check_count = 0
    for row in validation["results"]:
        if row["lab_id"] == "index":
            continue
        stem = Path(row["file"]).stem
        for condition in ["baseline", "intervention"]:
            path = (
                ROOT
                / "_notebook_runs"
                / stem
                / "lab_runs"
                / row["lab_id"]
                / condition
                / "result.json"
            )
            result = json.loads(path.read_text())
            assert all(x["passed"] for x in result["checks"])
            check_count += len(result["checks"])
            if row["lab_id"].startswith("V"):
                source = ROOT / f"experiments/volume{row['lab_id'][1]}.py"
            else:
                source = ROOT / "framework/pytorch_forensics.py"
            assert result["execution"]["embedded_source_sha256"] == sha(source)
            all_results.append(
                dict(condition=condition, notebook=row["file"], result=result)
            )
    assert len(all_results) == 100 and check_count == 465
    (ROOT / "docs/reference_results.json").write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    levels = Counter(x["evidence_level"] for x in coverage)
    environment = dict(
        Python=platform.python_version(),
        NumPy=np.__version__,
        SciPy=scipy.__version__,
        Matplotlib=matplotlib.__version__,
        PyTorch=str(torch.__version__),
        notebook_engine="IPython InteractiveShell; isolated process per notebook",
        device="CPU",
    )
    (ROOT / "docs/environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2) + "\n"
    )
    (ROOT / "docs/verification.md").write_text(f"""# 执行核验与证据范围

## 交付核对

|项目|核验结果|
|---|---:|
|章节Notebook|49|
|真实PyTorch专题|1|
|Colab总入口|1|
|逐节任务|364|
|实际按序执行的代码单元|{cell_count}|
|基线与单变量干预条件|{len(all_results)}|
|条件内数值检查|{check_count} / {check_count} 通过|
|由运行生成并嵌入的图|{images}|

覆盖核对按原书完整小节标题和顺序进行，每项都有操作、可观测量和验收条件。任务分布：机制核验{levels["mechanism"]}项，故障反例{levels["failure"]}项，迁移设计{levels["transfer_design"]}项，推导复盘{levels["reflection"]}项。

这些数字分别计数代码单元、实验条件和数值关系。迁移设计与推导任务留给学习者完成；数值检查通过不是掌握能力或真实业务有效性的认证。

## 实际执行方式

每份Notebook在独立Python进程中，通过IPython InteractiveShell从第一格执行到最后一格。执行后保留真实文本、表格和图像输出，逐一检查Notebook格式、执行序号、错误输出、源码哈希和结果JSON。全部51份共用同一CPU软件栈。托管Colab服务没有在本轮被打开或执行，GPU、AMP加速和分布式训练也未测量。

逐单元全套执行耗时约{validation["elapsed_seconds"]:.1f}秒，使用3个并行进程；这是本地交付检查的时间，不是模型训练效率的比较结果，也不是Colab运行时间承诺。

最后的教学文字修订保持已执行代码单元逐字一致，重新检查了文件格式及哈希。每章代码内的模型条件与`scope`仍是理解结果的主要边界。

## 软件环境

|组件|版本|
|---|---|
|Python|{environment["Python"]}|
|NumPy|{environment["NumPy"]}|
|SciPy|{environment["SciPy"]}|
|Matplotlib|{environment["Matplotlib"]}|
|PyTorch|{environment["PyTorch"]}|

原始记录见[逐Notebook执行记录](notebook_validation.json)、[全部条件结果](reference_results.json)和[源文件哈希](source_manifest.json)。图已嵌入Notebook，`artifacts`字段记录的是重新运行时生成的文件名。

## 关键反例确实触发

- V1-13：固定学习率和变化曲率的标量系统经过冻结边界后放大；曲率约束分支使用同一参数扰动流。
- V1-14：冲击乘积、第三次冲击后下一步的横向乘子、均值与均方稳定性的分歧均有独立解析核验。间隔增大时允许不跨界。
- V1-15：BF16存储舍入、裁剪与平均的不可交换、参数对象身份及提交时钟均有负对照。
- X01：真实PyTorch CPU训练中，默认第21步首次越界，降低稀有样本到达频率后为第29步；完整检查点恢复后的八次更新与连续训练一致。丢失优化器历史和错开Dropout随机状态分别产生可观测分歧。
- V4-12：保留默认设置中未达到冻结阈值的研究拒绝结果；代码正确并不要求研究结论接受候选。

真实数据中的失稳可能有不同原因。练习的目标是从原始观测构造可被反驳的解释，并通过状态一致、目标一致的对照检验修复。
""")
    (ROOT / "docs/reproducibility.md").write_text("""# 可复现与修改协议

## 学习者的运行单位

每次运行记录实验ID、种子、完整参数、实现哈希、软件版本和证据范围。基线与干预分别保存在`lab_runs/<ID>/baseline`与`intervention`中；独立短练习可能使用固定教学常数，说明写在对应单元前。

同一随机种子只能控制代码实际使用的随机源。比较宽度或模型结构时，还要固定输入、样本顺序、共享随机张量的映射及评价面板。X01明确区分批次生成器与Dropout随机状态。

## 修改时保留什么

先保持目标、数据、起始状态和预算固定，再改变一个更新规则或观测条件。参数修改通过`INTERVENTION`完成。要修改方程，展开多行`MODULE_SOURCE`，编辑后重新加载实现；重新运行基线与干预时产生的新哈希会写入结果。

源码文件位于`experiments/`与`framework/`。教材任务和答案位于`manual/`；`docs/principles.json`提供原理速读，`docs/chapter_references.json`提供逐章资料。重建脚本只使用本目录内文件。

## 怎样理解检查失败

检查验证的是具体数学关系或程序语义：独立递推与闭式是否相符、有限差分是否一致、故障对照是否触发。参数超出定义范围会被拒绝；随机均值比较具有明示的标准误和容差。改变生成过程或目标后，应重新推导期望关系，再解释失败。

故意不稳定的训练分支可以在一个成功的教学实验中出现。此时通过的检查是“独立推导准确预测了放大或状态分歧”，并非“这条训练轨迹稳定”。合法罕见样本与无效记录应在数据语义层先区分。

## 统计解释

独立轨迹重复、训练种子、未来时间块与候选搜索对应不同不确定性。重复同一训练样本不增加独立信息。时间区块重采样也依赖平稳性和块长等条件；运行一次bootstrap不足以证明区间对真实行情具有覆盖保证。

## 框架范围

主章节采用小型NumPy/SciPy机制模型。X01实际使用PyTorch CPU自动微分与优化器，含BatchNorm、Dropout和状态回放。BF16探针测CPU张量的存储舍入。GPU算子、混合精度加速、多设备随机状态、DDP归约和FSDP分片需要在对应环境重新执行检查。

测试环境版本见`environment.json`。Colab的依赖会变化；出现差异时先记录版本、修改的参数、最早失败单元和检查的原始观测。优先复核被声明的不变量，而不是要求所有随机曲线逐点相同。
""")
    allowed = [
        ROOT / "README.md",
        ROOT / "run_labs.py",
        ROOT / "build_notebooks.py",
        ROOT / "build_framework_notebook.py",
        ROOT / "build_index.py",
        ROOT / "execute_notebooks.py",
        ROOT / "finalize_release.py",
        ROOT / "requirements.txt",
        ROOT / "requirements-authoring.txt",
        ROOT / ".gitignore",
    ]
    allowed += (
        sorted((ROOT / "experiments").glob("*.py"))
        + sorted((ROOT / "framework").glob("*.py"))
        + sorted((ROOT / "framework").glob("*.md"))
    )
    allowed += (
        sorted((ROOT / "manual").glob("*.md"))
        + sorted((ROOT / "manual").glob("coverage_v*.json"))
        + paths
    )
    names = [
        "source_chapters.json",
        "chapter_references.json",
        "principles.json",
        "notebook_index.json",
        "documented_variants.json",
        "coverage.json",
        "coverage.csv",
        "notebook_validation.json",
        "reference_results.json",
        "environment.json",
        "verification.md",
        "reproducibility.md",
    ]
    allowed += [ROOT / "docs" / name for name in names]
    for path in allowed:
        assert path.is_file(), path
    manifest = dict(
        chapter_notebooks=49,
        framework_notebooks=1,
        index_notebooks=1,
        section_tasks=364,
        files=[
            dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha(p))
            for p in allowed
        ],
    )
    (ROOT / "docs/source_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            dict(
                files=len(allowed) + 1,
                notebooks=len(paths),
                code_cells=cell_count,
                conditions=len(all_results),
                checks=check_count,
                images=images,
                section_tasks=len(coverage),
                evidence_levels=levels,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

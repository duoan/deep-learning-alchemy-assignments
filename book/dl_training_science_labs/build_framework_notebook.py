#!/usr/bin/env python3
"""Build the real PyTorch bridge lab, without a repository-clone dependency."""
from pathlib import Path
import hashlib
import re
import nbformat as nbf
from build_notebooks import ROOT, REPOSITORY, PREFIX, BRANCH, SETUP, HELPERS, md, code, colab


def main():
    source=(ROOT/"framework/pytorch_forensics.py").read_text()
    lesson=(ROOT/"framework/pytorch_forensics.md").read_text()
    answers=(ROOT/"framework/pytorch_forensics_solutions.md").read_text()
    parts=re.split(r"(```python\s*\n.*?```)",lesson,flags=re.S)
    cells=[md(f'''# X01 · 真实 PyTorch 训练排障

**CPU · 合成数据 · 建议 90 分钟**

[全书索引](https://github.com/{REPOSITORY}/tree/{BRANCH}/{PREFIX}) · [Colab入口]({colab("X01_pytorch_training_forensics.ipynb")})

这份实验把第一卷第13—15章接到真实的 `nn.Module`、`autograd`、`SGD`、`AdamW`、`BatchNorm` 与 `Dropout`。
先预测，后运行，再检查修复是否恢复了对应不变量。代码自包含，无需克隆仓库或下载数据。
本实验明确使用 CPU；GPU 与分布式路径需要另外验证。
'''),md("## 先写下你要寻找的证据\n\n哪一个状态最先改变？损失变化之前，哪条不变量先失效？怎样只改变一项原因进行反事实回放？"),
        code('prediction = "填写三个时刻：首次稀有样本、局部越界、可见损失爆发。"'),code(SETUP),
        code('''#@title 准备 PyTorch
if importlib.util.find_spec("torch") is None:
    subprocess.check_call([sys.executable,"-m","pip","install","-q","torch"])
import torch
print("PyTorch:",torch.__version__,"本实验设备: CPU")
'''),code("#@title 完整PyTorch实现（展开可编辑）\nMODULE_SOURCE = r'''\n"+source+"'''.lstrip('\\n')\n"
        +'lab = types.ModuleType("pytorch_forensics")\nexec(compile(MODULE_SOURCE,"pytorch_forensics.py","exec"),lab.__dict__)\n'
        +'CHAPTER = 1\nLAB_ID = "X01"\n',hidden=True),
        code('''#@title 设置基线和单变量干预
SEED = 0 #@param {type:"integer"}
PARAMETERS = {"rare_every": 2}
INTERVENTION = {"rare_every": 4}
OUTPUT_ROOT = Path("lab_runs") / LAB_ID
'''),code(HELPERS,hidden=True),md("## 运行基线\n\n先定位最早跨界的更新，再看最终损失。以下不同子实验各自有清楚的控制条件，不能把它们拼成同一训练轨迹。"),
        code('baseline = run_condition("baseline", PARAMETERS)'),md("## 改变稀有事件间隔\n\n同样保留所有合法尾部样本，改变新增样本到达的时间。预测第五条稀有样本什么时候到达，以及稳定界是否发生改变。"),
        code('variant = run_condition("intervention",{**PARAMETERS,**INTERVENTION})\n'
             'print("首次越界步数:",baseline["metrics"]["first_unstable_update"],"→",variant["metrics"]["first_unstable_update"])')]
    for part in parts:
        if part.startswith("```python"):
            snippet=re.sub(r"^```python\s*\n|```$","",part).strip()
            for name in ["cumulative_risk_training","checkpoint_replay","branch_and_identity_forensics","bf16_probe"]:
                snippet=re.sub(r"\b"+name+r"\(","lab."+name+"(",snippet)
            cells.append(code(snippet))
        elif part.strip():
            part=re.sub(r"^# 扩展实验 X01[^\n]*\n","",part)
            cells.append(md(part))
    cells += [md("## 保存你的故障分析\n\n每项都写出原始观测、只改变一项机制的对照，以及修复后的验收。"),
        code('''learning_record = {
    "lab_id": LAB_ID, "prediction": prediction,
    "earliest_failed_invariant": "填写状态、数值、发生时点",
    "counterfactual": "说明只改了哪个状态或更新规则",
    "repair_evidence": "填写修复后恢复的关系，以及未覆盖的系统条件",
}
(OUTPUT_ROOT/"learning_record.json").write_text(json.dumps(learning_record,ensure_ascii=False,indent=2))
'''),md("## 参考解答\n\n<details>\n<summary>完成判断后展开</summary>\n\n"+answers+"\n\n</details>"),
        md('''## 官方框架文档

- [Optimizer.zero_grad：None 与零梯度的区别](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html)
- [模型与训练检查点的保存恢复](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- [可重复性与随机状态](https://docs.pytorch.org/docs/stable/notes/randomness.html)

同一软件栈内成功回放，不自动保证跨版本、跨硬件位级一致。
'''),code('''import shutil
archive = shutil.make_archive(str(OUTPUT_ROOT)+"_results","zip",OUTPUT_ROOT)
print("结果压缩包:",Path(archive).relative_to(Path.cwd()))
''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python"},"colab":{"name":"X01 真实PyTorch训练排障","provenance":[],"toc_visible":True},
        "training_science":{"lab_id":"X01","framework":"PyTorch CPU","source_sha256":hashlib.sha256(source.encode()).hexdigest()}})
    for i,c in enumerate(nb.cells):c["id"]=hashlib.sha256(f"X01-{i}".encode()).hexdigest()[:12]
    nbf.validate(nb);nbf.write(nb,ROOT/"notebooks/X01_pytorch_training_forensics.ipynb")
    print("Built X01 PyTorch notebook")


if __name__=="__main__":main()

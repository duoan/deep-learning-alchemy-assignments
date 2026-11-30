#!/usr/bin/env python3
"""Build self-contained Colab notebooks from reviewed sources and lab lessons."""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import importlib
import json
from pathlib import Path
import re
import textwrap

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
REPOSITORY = "duoan/deep-learning-alchemy-assignments"
PREFIX = "training-science-labs"
BRANCH = "main"
VOLUMES = {1:"优化动力学与训练排障", 2:"损失几何、中心流与谱诊断", 3:"结构、传播与序列学习", 4:"泛化、时序评估与决策学习"}


def colab(filename):
    return f"https://colab.research.google.com/github/{REPOSITORY}/blob/{BRANCH}/{PREFIX}/notebooks/{filename}"


def split_chapters(path):
    text = path.read_text()
    starts = list(re.finditer(r"^# [^\n]*?\b(V[1-4]-\d{2})\b[^\n]*", text, re.M))
    return {m.group(1): text[m.start():starts[i+1].start() if i+1 < len(starts) else len(text)].strip()
            for i,m in enumerate(starts)}


def read_references(volume,chapter):
    # This source bibliography is supplied with the reviewed book, not invented URLs.
    source = ROOT/"docs"/"chapter_references.json"
    if source.exists():
        return json.loads(source.read_text()).get(f"V{volume}-{chapter:02d}", [])
    return []


def md(text):
    return nbf.v4.new_markdown_cell(text.strip()+"\n")


def code(text, hidden=False):
    return nbf.v4.new_code_cell(text.strip()+"\n",metadata={"cellView":"form"} if hidden else {})


SETUP = '''#@title 1. 准备运行环境（CPU即可）
import importlib.util, subprocess, sys
missing = [name for name in ("numpy", "scipy", "matplotlib") if importlib.util.find_spec(name) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
import ast, hashlib, html, json, platform, time, types
from pathlib import Path
from IPython.display import display, HTML, Image, Code
import numpy as np, scipy, matplotlib
print({"Python": platform.python_version(), "NumPy": np.__version__,
       "SciPy": scipy.__version__, "Matplotlib": matplotlib.__version__, "device": "CPU"})
'''


HELPERS = '''#@title 显示与记录函数
def flatten(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            result.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    else:
        result[prefix] = value
    return result

def short(value, maximum=160):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    return text if len(text) <= maximum else text[:maximum] + " …"

def html_table(headers, rows):
    head = "<tr>" + "".join(f"<th>{html.escape(str(x))}</th>" for x in headers) + "</tr>"
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in row) + "</tr>" for row in rows)
    display(HTML("<table>" + head + body + "</table>"))

def run_condition(name, config):
    directory = OUTPUT_ROOT / name
    start = time.perf_counter()
    result = lab.run(CHAPTER, SEED, directory, config)
    result["execution"] = {"elapsed_seconds": time.perf_counter()-start,
        "embedded_source_sha256": hashlib.sha256(MODULE_SOURCE.encode()).hexdigest(),
        "Python": platform.python_version(), "NumPy": np.__version__,
        "SciPy": scipy.__version__, "Matplotlib": matplotlib.__version__, "device":"CPU"}
    (directory / "result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    failed = [c for c in result["checks"] if not c["passed"]]
    print(f"{result['lab_id']} / {name}: {len(result['checks'])-len(failed)}/{len(result['checks'])} checks passed")
    html_table(["检查", "通过", "实际观测", "参照"],
        [(c["name"], c["passed"], short(c["observed"]), short(c["expected"])) for c in result["checks"]])
    print("证据范围:",result["scope"])
    html_table(["观测量（展开字典可看完整数据）", "结果"],
        [(k, short(v)) for k,v in list(flatten(result["metrics"]).items())[:70]])
    for artifact in result["artifacts"]:
        if artifact.lower().endswith(".png"):
            display(Image(filename=str(directory/artifact), width=900))
    if failed:
        raise AssertionError("检查失败：先核对控制变量和公式，再解释曲线。完整结果已保存。")
    return result
'''


def chapter_notebook(volume,chapter,lesson,solution,coverage):
    module = importlib.import_module(f"experiments.volume{volume}")
    spec = module.REGISTRY[chapter]
    label = f"V{volume}-{chapter:02d}"
    source = Path(module.__file__).read_text()
    found = re.search(r"--set\s+([\w_]+)=([^\s`]+)",lesson)
    if not found:
        raise ValueError(f"No documented single-parameter intervention: {label}")
    key,raw = found.groups()
    variant = {key:json.loads(raw)}
    if key not in spec["parameters"]:
        raise ValueError(f"Undeclared parameter in {label}: {key}")
    if variant[key] == spec["parameters"][key]:
        raise ValueError(f"Variant must change the parameter: {label}")
    snippets = re.findall(r"```python\s*\n(.*?)```",lesson,re.S)
    lesson = re.sub(r"```python\s*\n.*?```","独立复算代码已放在本 Notebook 的“深入检查”代码单元中。",lesson,flags=re.S)
    lesson = re.sub(r"!\[[^\]]*\]\([^\n]*\)(?:\{[^\n]*\})?", "实验图由下方代码生成，并已保留参考执行输出。", lesson)
    lesson = re.sub(r"\[查看本章的图与参考输出\]\(\.\./notebooks/V\d_\d{2}\.ipynb\)",
                    "实验图由下方代码生成，并已保留参考执行输出。", lesson)
    # Shell examples remain reference-only: a new Colab runtime does not need repository files.
    lesson = re.sub(r"```bash\n(.*?)```",lambda m:"<details>\n<summary>仓库克隆后可用的本地命令</summary>\n\n```bash\n"+m.group(1)+"```\n\n</details>",lesson,flags=re.S)
    lesson = re.sub(r"^# 实验 V[1-4]-\d{2}[^\n]*\n", "", lesson)
    solution = re.sub(r"^# [^\n]*?\bV[1-4]-\d{2}\b[^\n]*\n", "", solution)
    theory = ROOT/"docs"/"principles.json"
    principle = json.loads(theory.read_text()).get(label,"") if theory.exists() else ""
    cells = [md(f"""# {label} · {spec['title']}

**第{volume}卷 · {VOLUMES[volume]}｜建议学习 {spec['minutes']} 分钟｜CPU 即可**

{spec['description']}

[全书入口](https://github.com/{REPOSITORY}/tree/{BRANCH}/{PREFIX}) · [在 Colab 打开](https://colab.research.google.com/github/{REPOSITORY}/blob/{BRANCH}/{PREFIX}/notebooks/V{volume}_{chapter:02d}.ipynb)

这是中文研究教材的独立配套实验，不是斯坦福课程的官方作业或答案。

**操作顺序：先预测 → 基线 → 单变量干预 → 检查内部状态 → 解释修复 → 记录适用边界。**
所有实验代码已嵌入本文件，无需下载数据或克隆仓库。第一次可从上到下运行全部单元；实战学习时请在运行前写出预测。
代码检查验证具体数值关系，学习任务中的迁移设计、证明条件和反事实需要你独立完成。
""")]
    if principle: cells.append(md("## 第一性原理速读\n\n"+principle))
    cells += [md(lesson), md("## 写下预测\n\n运行前，用三句话说明：改变哪一个状态或算子？预期哪一个可观测量变化？看到什么结果会推翻你的解释？"),
        code('prediction = "请在运行前填写：机制、方向、反证条件。"\nprint(prediction)'),code(SETUP)]
    source_literal = "r'''\n" + source + "'''.lstrip('\\n')" if "'''" not in source else repr(source)
    cells.append(code("#@title 2. 自包含实验实现（可展开阅读和修改）\n"
        + "MODULE_SOURCE = " + source_literal + "\n"
        +f'lab = types.ModuleType("volume{volume}_lab")\n'
        +f'exec(compile(MODULE_SOURCE, "embedded_volume{volume}.py", "exec"), lab.__dict__)\n'
        +f'CHAPTER = {chapter}\nLAB_ID = "{label}"\n'
        +'print("实验实现已加载。源码SHA256:", hashlib.sha256(MODULE_SOURCE.encode()).hexdigest())',hidden=True))
    cells.append(md("## 选择控制变量\n\n`PARAMETERS` 是基线参数。`INTERVENTION` 默认只改变一个参数；保持种子相同。先运行默认设置再修改。重复运行会更新该条件自己的输出文件。"))
    cells.append(code(f'''#@title 3. 基线与单变量干预
SEED = 0 #@param {{type:"integer"}}
PARAMETERS = {repr(spec["parameters"])}
INTERVENTION = {repr(variant)}
OUTPUT_ROOT = Path("lab_runs") / LAB_ID
print("基线", PARAMETERS)
print("干预", INTERVENTION)
'''))
    cells.append(code(HELPERS,hidden=True))
    cells.append(md("## 基线：把观测接到假设上\n\n先读每一条检查的‘实际观测’和‘参照’，再看曲线。完整数值保存在 `baseline['metrics']` 和运行目录中的 `result.json`。"))
    cells.append(code('baseline = run_condition("baseline", PARAMETERS)'))
    cells.append(md("## 干预：只改变一个机制\n\n图的变化不必是‘更好’。请解释哪一个方程预测了变化；默认数值检查通过也不等于干预在真实模型上更有效。"))
    cells.append(code('variant_parameters = {**PARAMETERS, **INTERVENTION}\n'
        'variant = run_condition("intervention", variant_parameters)\n'
        'left, right = flatten(baseline["metrics"]), flatten(variant["metrics"])\n'
        'html_table(["量", "基线", "干预"], [(key,short(value),short(right.get(key))) for key,value in list(left.items())[:70]])'))
    cells.append(md("## 深入检查：读到产生观测的那几行\n\n下面显示本章核心函数。要改变噪声、状态更新顺序或损失定义，可展开上方‘自包含实验实现’，修改 `MODULE_SOURCE` 中相应代码，再重新运行加载与实验单元。参数修改只需重跑参数及后续单元。"))
    if volume == 1: runner = module._RUNNERS[chapter]
    elif volume == 2: runner = module._EXPERIMENTS[chapter-1]
    elif volume == 3: runner = module._FUNCTIONS[chapter-1]
    else: runner = module.LABS[chapter]
    runner_name = runner.__name__
    cells.append(code(f'tree = ast.parse(MODULE_SOURCE)\n'
        f'node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "{runner_name}")\n'
        'display(Code(ast.get_source_segment(MODULE_SOURCE, node), language="python"))'))
    for i,snippet in enumerate(snippets,1):
        cells += [md(f"### 独立复算 {i}\n\n先预测输出，再用这段独立计算核对核心关系。它可能使用固定的教学常数，不自动继承上方参数。"),code(snippet)]
    rows = [(c["task_id"],c["evidence_level"],c["section"]) for c in coverage]
    cells.append(md("## 逐节完成记录\n\n上面的逐节任务与原书二级小节一一对应。证据层级：`mechanism` 为机制核验，`failure` 为故障反例，`transfer_design` 为待迁移的研究设计，`reflection` 为推导或复盘。\n\n"
        +"|任务|证据层级|原书小节|\n|---|---|---|\n"+"\n".join(f"|{a}|{b}|{c}|" for a,b,c in rows)))
    cells.append(code('learning_record = {\n'
        '    "lab_id": LAB_ID, "prediction": prediction,\n'
        '    "changed_variable": INTERVENTION,\n'
        '    "observation": "填写实际指标、图中位置及运行条件",\n'
        '    "causal_explanation": "写出状态变化到观测变化的链条",\n'
        '    "counterevidence": "说明什么结果会推翻该解释",\n'
        '    "repair_and_limit": "说明修复针对哪一环、在什么条件下失效",\n'
        '    "completed_tasks": [],\n'
        '}\n'
        '(OUTPUT_ROOT/"learning_record.json").write_text(json.dumps(learning_record, ensure_ascii=False, indent=2))\n'
        'print("实验记录已写入", OUTPUT_ROOT/"learning_record.json")'))
    cells.append(md("## 参考答案\n\n先保存你的判断，再展开核对。数值排名若随种子改变，应回到假设和不变量。\n\n<details>\n<summary>展开参考推理与边界</summary>\n\n"+solution+"\n\n</details>"))
    references = read_references(volume,chapter)
    if references:
        cells.append(md("## 原始研究与文档\n\n下面是原书本章使用的参考资料。Notebook 中的构造、测量和来源的结论要分别判断。\n\n"+"\n\n".join(references)))
    cells.append(md("## 保存自己的实验\n\n在 Colab 中保存一份副本后修改，学习记录和完整结果位于左侧文件面板的 `lab_runs/`。下方单元打包本次实验；它只生成压缩包，下载时在文件面板选择该文件即可。"))
    cells.append(code('import shutil\narchive = shutil.make_archive(str(OUTPUT_ROOT)+"_results", "zip", OUTPUT_ROOT)\nprint("结果压缩包:", Path(archive).relative_to(Path.cwd()))'))
    nb = nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python","version":"3.12"},
        "colab":{"name":f"{label} {spec['title']}","provenance":[],"toc_visible":True},
        "training_science":{"lab_id":label,"volume":volume,"chapter":chapter,"section_tasks":len(coverage),
            "source_sha256":hashlib.sha256(source.encode()).hexdigest(),"baseline_seed":0,"documented_intervention":variant}})
    for i,cell in enumerate(nb.cells):cell["id"] = hashlib.sha256(f"{label}-{i}".encode()).hexdigest()[:12]
    nbf.validate(nb)
    return nb,variant


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--volume",type=int,choices=[1,2,3,4]);args=parser.parse_args()
    source_chapters=json.loads((ROOT/"docs/source_chapters.json").read_text())
    all_coverage=[];index=[];variants={}
    for volume in ([args.volume] if args.volume else range(1,5)):
        lessons=split_chapters(ROOT/f"manual/volume{volume}_labs.md")
        answers=split_chapters(ROOT/f"manual/volume{volume}_solutions.md")
        cov=json.loads((ROOT/f"manual/coverage_v{volume}.json").read_text())
        expected=[(c["number"],s) for c in source_chapters[str(volume)] for s in c["sections"]]
        got=[(c["chapter"],c["section"]) for c in cov]
        if got!=expected:raise ValueError(f"Coverage is not an exact ordered match in volume {volume}")
        if len({c["task_id"] for c in cov})!=len(cov):raise ValueError("Duplicate task IDs")
        all_coverage.extend(cov)
        module=importlib.import_module(f"experiments.volume{volume}")
        for chapter,spec in module.REGISTRY.items():
            label=f"V{volume}-{chapter:02d}"
            tasks=[c for c in cov if c["chapter"]==chapter]
            nb,variant=chapter_notebook(volume,chapter,lessons[label],answers[label],tasks)
            file=f"V{volume}_{chapter:02d}.ipynb"
            nbf.write(nb,ROOT/"notebooks"/file)
            variants[label]=variant
            index.append(dict(lab_id=label,title=spec["title"],file=file,tasks=len(tasks),minutes=spec["minutes"],colab=colab(file)))
    (ROOT/"docs/notebook_index.json").write_text(json.dumps(index,ensure_ascii=False,indent=2)+"\n")
    (ROOT/"docs/documented_variants.json").write_text(json.dumps(variants,ensure_ascii=False,indent=2)+"\n")
    (ROOT/"docs/coverage.json").write_text(json.dumps(all_coverage,ensure_ascii=False,indent=2)+"\n")
    with (ROOT/"docs/coverage.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_coverage[0]));writer.writeheader();writer.writerows(all_coverage)
    print(f"Built {len(index)} notebooks and audited {len(all_coverage)} section tasks")


if __name__=="__main__":main()

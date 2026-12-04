#!/usr/bin/env python3
"""Build the clean, readable PyTorch forensics notebook without MODULE_SOURCE."""

from __future__ import annotations

import ast
import hashlib
import re

from build_notebooks import (
    BRANCH,
    DISPLAY_HELPERS,
    PREFIX,
    REPOSITORY,
    ROOT,
    code,
    colab,
    make_notebook,
    md,
    source_segment,
    write_notebook,
)


def _extract_defs(source: str, names: list[str]) -> str:
    tree = ast.parse(source)
    by_name = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    return "\n\n\n".join(source_segment(source, by_name[n]) for n in names)


def main() -> None:
    source = (ROOT / "framework/pytorch_forensics.py").read_text()
    lesson = (ROOT / "framework/pytorch_forensics.md").read_text()
    answers = (ROOT / "framework/pytorch_forensics_solutions.md").read_text()
    answers_body = re.sub(r"^# [^\n]+\n+", "", answers.strip())

    # Split lesson by H2 headings
    body = re.sub(r"^# [^\n]+\n+", "", lesson.strip())
    matches = list(re.finditer(r"^## ([^\n]+)\n+", body, re.M))
    intro = body[: matches[0].start()].strip() if matches else ""
    sections = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        sections.append((m.group(1).strip(), body[m.end() : end].strip()))

    def split_prose_and_code(sec_body: str) -> list[tuple[str, str]]:
        parts = re.split(r"(```python\s*\n.*?```)", sec_body, flags=re.S)
        out = []
        for part in parts:
            if part.startswith("```python"):
                snippet = re.sub(r"^```python\s*\n|```$", "", part).strip()
                out.append(("code", snippet))
            elif part.strip():
                out.append(("md", part.strip()))
        return out

    # Inline run_forensics (same logic & checks as framework/pytorch_forensics.py, plotting inline)
    run_source = _extract_defs(source, ["run"])
    run_source = run_source.replace(
        'def run(chapter=1, seed=0, out_dir=Path("results/X01"), overrides=None):',
        "def run_forensics(rare_every=2, seed=0):",
    )
    run_source = run_source.replace(
        '    if chapter != 1:\n        raise ValueError("X01 has one entry (chapter=1)")\n'
        '    p = REGISTRY[1]["parameters"].copy()\n'
        '    if set(overrides or {}) - set(p):\n        raise ValueError("unknown X01 parameter")\n'
        "    p.update(overrides or {})\n"
        '    every = p["rare_every"]',
        '    p = {"rare_every": rare_every}\n    every = rare_every',
    )
    run_source = run_source.replace(
        "    output = Path(out_dir)\n"
        "    output.mkdir(parents=True, exist_ok=True)\n"
        '    fig.savefig(output / "forensics.png", dpi=140)\n'
        "    plt.close(fig)",
        "    plt.show()",
    )
    run_source = run_source.replace(
        '"title": REGISTRY[1]["title"],',
        '"title":"在真实PyTorch训练中定位延迟失稳和状态丢失",',
    )

    cells = [
        md(
            f"# X01 · 真实 PyTorch 训练排障\n\n"
            f"**CPU · 合成数据 · 建议 90 分钟**\n\n"
            f"[全书入口](https://github.com/{REPOSITORY}/tree/{BRANCH}/{PREFIX}) · "
            f"[在 Colab 打开]({colab('X01_pytorch_training_forensics.ipynb')})\n\n"
            f"这份实验把第一卷第 13—15 章接到真实的 `nn.Module`、`autograd`、`SGD`、`AdamW`、`BatchNorm` 与 `Dropout`。\n"
            f"{intro}"
        ),
    ]

    # Section 0: Pre-run predictions
    if sections:
        cells.append(md(f"## 1. {sections[0][0]}\n\n{sections[0][1]}"))
    cells.append(
        code(
            'prediction = """\n'
            "1. 三个时刻先后顺序（首次稀有样本 / 首次越过曲率界 / 损失肉眼明显变大）：___\n"
            "2. 忘记 AdamW 历史后，先暴露问题的是（首次前向损失 / 首次更新后参数）：___\n"
            "3. None vs 显式零梯度、替换新 nn.Parameter 后的更新预期：___\n"
            '"""\n'
            "print(prediction.strip())"
        )
    )

    # Imports + helpers
    cells.append(
        code(
            "from copy import deepcopy\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import pandas as pd\n"
            "import torch\n"
            "from IPython.display import display\n"
            "from torch import nn\n\n"
            'plt.rcParams["figure.dpi"] = 120\n'
            'pd.set_option("display.max_columns", None)\n'
            'pd.set_option("display.width", 120)\n'
            'print(f"PyTorch {torch.__version__} (device: CPU)")'
        )
    )
    cells.append(
        code(DISPLAY_HELPERS + "\n\n\n" + _extract_defs(source, ["check", "flatten"]))
    )

    # Experiment 1: Cumulative risk training
    if len(sections) > 1:
        heading, sec_body = sections[1]
        parts = split_prose_and_code(sec_body)
        cells.append(md(f"## 2. {heading}\n\n" + parts[0][1]))
        cells.append(code(_extract_defs(source, ["cumulative_risk_training"])))
        for kind, content in parts[1:]:
            cells.append(code(content) if kind == "code" else md(content))

    # Experiment 2: Checkpoint replay
    if len(sections) > 2:
        heading, sec_body = sections[2]
        parts = split_prose_and_code(sec_body)
        cells.append(md(f"## 3. {heading}\n\n" + parts[0][1]))
        cells.append(
            code(
                _extract_defs(
                    source,
                    [
                        "CheckpointNet",
                        "training_objects",
                        "advance",
                        "checkpoint_replay",
                        "_checkpoint_replay",
                    ],
                )
            )
        )
        for kind, content in parts[1:]:
            cells.append(code(content) if kind == "code" else md(content))

    # Experiment 3: Branch & parameter identity + BF16 probe
    if len(sections) > 3:
        heading, sec_body = sections[3]
        parts = split_prose_and_code(sec_body)
        cells.append(md(f"## 4. {heading}\n\n" + parts[0][1]))
        cells.append(
            code(
                _extract_defs(
                    source,
                    ["TwoBranches", "branch_and_identity_forensics", "bf16_probe"],
                )
            )
        )
        for kind, content in parts[1:]:
            cells.append(code(content) if kind == "code" else md(content))

    # Combined forensic suite: Baseline (rare_every=2) & Intervention (rare_every=4)
    cells.append(
        md(
            "## 5. 完整排障验收：基线（`rare_every=2`）与单变量干预（`rare_every=4`）\n\n"
            "下面的 `run_forensics` 汇总四组实验、运行全部 9 项自动数值验收，并绘制四联诊断图。"
        )
    )
    cells.append(code(run_source))
    cells.append(
        code(
            "SEED = 0\n\n"
            "baseline = run_forensics(rare_every=2, seed=SEED)\n"
            'show_results(baseline, title="Baseline (rare_every=2)")'
        )
    )
    cells.append(
        code(
            "variant = run_forensics(rare_every=4, seed=SEED)\n"
            'show_results(variant, title="Intervention (rare_every=4)")\n'
            'print("首次越界步数:", baseline["metrics"]["first_unstable_update"], "->", variant["metrics"]["first_unstable_update"])'
        )
    )

    # Completion standard
    if len(sections) > 4:
        cells.append(md(f"## 6. {sections[4][0]}\n\n{sections[4][1]}"))

    # Reference answers + Official docs
    cells.append(
        md(
            "## 7. 参考解答与官方文档\n\n"
            "<details>\n"
            "<summary>完成判断后点击展开参考解答</summary>\n\n"
            f"{answers_body}\n\n"
            "</details>\n\n"
            "### 官方框架文档\n\n"
            "- [Optimizer.zero_grad：None 与零梯度的区别](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html)\n"
            "- [模型与训练检查点的保存恢复](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)\n"
            "- [可重复性与随机状态](https://docs.pytorch.org/docs/stable/notes/randomness.html)\n\n"
            "同一软件栈内成功回放，不自动保证跨版本、跨硬件位级一致。"
        )
    )

    metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
        "colab": {
            "name": "X01 真实PyTorch训练排障",
            "provenance": [],
            "toc_visible": True,
        },
        "training_science": {
            "lab_id": "X01",
            "framework": "PyTorch CPU",
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        },
    }
    nb = make_notebook(cells, metadata, "X01")
    write_notebook(nb, ROOT / "notebooks/X01_pytorch_training_forensics.ipynb")
    print("Built clean X01 PyTorch notebook")


if __name__ == "__main__":
    main()

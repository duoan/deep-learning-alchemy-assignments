#!/usr/bin/env python3
"""Build clean, readable, self-contained chapter notebooks without MODULE_SOURCE."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPOSITORY = "duoan/deep-learning-alchemy-assignments"
PREFIX = "training-science-labs"
BRANCH = "main"
VOLUMES = {
    1: "优化动力学与训练排障",
    2: "损失几何、中心流与谱诊断",
    3: "结构、传播与序列学习",
    4: "泛化、时序评估与决策学习",
}


def colab(filename: str) -> str:
    return f"https://colab.research.google.com/github/{REPOSITORY}/blob/{BRANCH}/{PREFIX}/notebooks/{filename}"


def _to_lines(text: str) -> list[str]:
    lines = text.strip().splitlines()
    if not lines:
        return []
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def source_segment(source: str, node: ast.AST) -> str:
    segment = ast.get_source_segment(source, node)
    if segment is None:
        raise ValueError("Cannot extract an AST node without a source location")
    return segment


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _to_lines(text),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _to_lines(text),
    }


def make_notebook(cells: list[dict], metadata: dict, id_prefix: str) -> dict:
    for i, cell in enumerate(cells):
        cell["id"] = hashlib.sha256(f"{id_prefix}-{i}".encode()).hexdigest()[:12]
    return {
        "cells": cells,
        "metadata": metadata,
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(nb: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")


def split_chapters(path: Path) -> dict[str, str]:
    text = path.read_text()
    starts = list(re.finditer(r"^# [^\n]*?\b(V[1-4]-\d{2})\b[^\n]*", text, re.M))
    return {
        m.group(1): text[
            m.start() : starts[i + 1].start() if i + 1 < len(starts) else len(text)
        ].strip()
        for i, m in enumerate(starts)
    }


def split_h2_sections(chapter_md: str) -> tuple[str, list[tuple[str, str]]]:
    body = re.sub(r"^# [^\n]+\n+", "", chapter_md.strip())
    matches = list(re.finditer(r"^## ([^\n]+)\n+", body, re.M))
    if not matches:
        return body.strip(), []
    preamble = body[: matches[0].start()].strip()
    sections = []
    for i, m in enumerate(matches):
        heading = m.group(1).strip()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        sections.append((heading, body[m.end() : end].strip()))
    return preamble, sections


def clean_prose(text: str) -> str:
    text = re.sub(r"```bash\s*\n.*?```", "", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^\n]*\)(?:\{[^\n]*\})?", "", text)
    text = re.sub(r"\[查看本章的图与参考输出\]\([^\)]+\)", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_references(volume: int, chapter: int) -> list[str]:
    source = ROOT / "docs" / "chapter_references.json"
    if source.exists():
        return json.loads(source.read_text()).get(f"V{volume}-{chapter:02d}", [])
    return []


DISPLAY_HELPERS = """def _flatten_metrics(value, prefix=""):
    out = {}
    if isinstance(value, dict):
        for k, v in value.items():
            out.update(_flatten_metrics(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix] = value
    return out


def _fmt(value, max_len=100):
    if isinstance(value, (np.floating, float)):
        return f"{float(value):.6g}"
    if isinstance(value, np.ndarray):
        value = value.tolist()
    text = str(value)
    return text if len(text) <= max_len else text[:max_len] + " …"


def show_results(result, title=""):
    checks = result["checks"]
    passed = sum(bool(c["passed"]) for c in checks)
    header = f"{result['lab_id']} · {title}" if title else result["lab_id"]
    print(f"{header}: {passed}/{len(checks)} checks passed")

    checks_df = pd.DataFrame([
        {"检查项": c["name"], "通过": c["passed"], "实测": _fmt(c["observed"]), "参照": _fmt(c["expected"])}
        for c in checks
    ])
    display(checks_df)

    metrics_df = pd.DataFrame([
        {"指标": k, "数值": _fmt(v)}
        for k, v in list(_flatten_metrics(result["metrics"]).items())[:50]
    ])
    display(metrics_df)
    print("证据边界:", result["scope"])

    if passed < len(checks):
        raise AssertionError("存在未通过的数值检查，请先核对公式与控制变量。")


def compare_results(baseline, variant):
    left = _flatten_metrics(baseline["metrics"])
    right = _flatten_metrics(variant["metrics"])
    rows = [
        {"指标": k, "基线": _fmt(v), "干预": _fmt(right.get(k))}
        for k, v in list(left.items())[:50]
    ]
    display(pd.DataFrame(rows))"""


VOLUME_INLINE_HELPERS = {
    1: {
        "_plain": """def _plain(v):
    if isinstance(v, np.ndarray):
        return [_plain(x) for x in v.tolist()]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v""",
        "_check": """def _check(name, observed, expected, passed):
    return dict(name=name, observed=_plain(observed), expected=_plain(expected), passed=bool(passed))""",
        "_close": """def _close(name, observed, expected, atol=1e-10, rtol=1e-8):
    return _check(name, observed, expected, np.allclose(observed, expected, atol=atol, rtol=rtol))""",
        "_number": """def _number(p, k, low, high, integer=False):
    v = p[k]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or not low <= v <= high:
        raise ValueError(f"{k} 必须在 [{low}, {high}] 内")
    if integer and int(v) != v:
        raise ValueError(f"{k} 必须是整数")
    return int(v) if integer else float(v)""",
        "_finish": """def _finish(out, fig, metrics, checks, scope, arrays=None):
    fig.tight_layout()
    plt.show()
    return dict(metrics=_plain(metrics), checks=_plain(checks), scope=scope, arrays=arrays or {})""",
    },
    2: {
        "_check": """def _check(name, observed, expected, condition):
    return dict(name=name, observed=observed, expected=expected, passed=bool(condition))""",
        "_in_range": """def _in_range(value, lo, hi, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise ValueError(f"参数必须在 [{lo}, {hi}] 内")
    if integer and int(value) != value:
        raise ValueError("参数必须是整数")
    return int(value) if integer else float(value)""",
        "_table": """def _table(path, headers, columns):
    return pd.DataFrame(dict(zip(headers, columns)))""",
        "_finish": """def _finish(out, fig, metrics, checks, scope, tables=()):
    fig.tight_layout()
    plt.show()
    return dict(metrics=metrics, checks=checks, scope=scope)""",
    },
    3: {
        "check": """def check(name, passed, observed, expected):
    return dict(name=name, passed=bool(passed), observed=observed, expected=expected)""",
        "close": """def close(name, error, tol=1e-8):
    return check(name, abs(error) <= tol, float(abs(error)), f"绝对误差 ≤ {tol:g}")""",
        "draw": """def draw(out, xlabel, ylabel, series, *, log=False):
    fig, ax = plt.subplots(figsize=(6.8, 3.6), layout="constrained")
    for label, x, y in series:
        ax.plot(x, y, marker="o", markersize=3, label=label)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    plt.show()""",
    },
    4: {
        "bounds": """def bounds(x, lo, hi, integer=False):
    if (isinstance(x, bool) or not isinstance(x, (float, int)) or
        not math.isfinite(x) or not lo <= x <= hi or (integer and int(x) != x)):
        raise ValueError(f"parameter must be {'an integer' if integer else 'a number'} in [{lo}, {hi}]")
    return int(x) if integer else float(x)""",
        "check": """def check(name, passed, observed, expected):
    return dict(name=name, passed=bool(passed), observed=observed, expected=expected)""",
        "near": """def near(name, discrepancy, tol=1e-9):
    return check(name, abs(discrepancy) < tol, float(discrepancy), f"absolute error < {tol:g}")""",
        "panels": """def panels():
    return plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained")""",
        "lines": """def lines(ax, x, groups, xlabel, ylabel):
    for label, values in groups.items():
        ax.plot(x, values, marker="." if len(x) < 40 else None, label=label)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)""",
        "bars": """def bars(ax, labels, values, ylabel):
    ax.bar(labels, values, color=["#007C83", "#D16F36", "#4A6591", "#916598"][:len(labels)])
    ax.set(ylabel=ylabel)
    ax.tick_params(axis="x", labelsize=8)""",
    },
}


def extract_chapter_code(volume: int, chapter: int, module, spec: dict) -> dict:
    """Extract ONLY this chapter's imports, helpers, math functions, and runner via AST."""
    source = Path(module.__file__).read_text()
    tree = ast.parse(source)

    top_funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    func_order = {
        n.name: idx for idx, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef)
    }

    import_map: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name
                import_map[name] = f"import {alias.name}" + (
                    f" as {alias.asname}" if alias.asname else ""
                )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.asname or alias.name
                import_map[name] = f"from {node.module} import {alias.name}" + (
                    f" as {alias.asname}" if alias.asname else ""
                )

    if volume == 1:
        runner = module._RUNNERS[chapter]
    elif volume == 2:
        runner = module._EXPERIMENTS[chapter - 1]
    elif volume == 3:
        runner = module._FUNCTIONS[chapter - 1]
    else:
        runner = module.LABS[chapter]
    runner_name = runner.__name__

    deps: set[str] = set()

    def visit(fn_name: str) -> None:
        if fn_name in deps or fn_name not in top_funcs:
            return
        deps.add(fn_name)
        for child in ast.walk(top_funcs[fn_name]):
            if isinstance(child, ast.Name) and child.id in top_funcs:
                visit(child.id)

    visit(runner_name)

    inline_helper_defs = VOLUME_INLINE_HELPERS[volume]
    used_inline_helpers = [name for name in inline_helper_defs if name in deps]
    math_helper_names = sorted(
        (deps - {runner_name} - set(inline_helper_defs.keys()) - {"_plain", "clean"}),
        key=lambda n: func_order[n],
    )

    # Determine extra imports referenced in chapter math helpers + runner + used inline helpers
    code_nodes = [top_funcs[n] for n in [*math_helper_names, runner_name]]
    referenced_names: set[str] = set()
    for node in code_nodes:
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                referenced_names.add(child.id)
    for h_name in used_inline_helpers:
        for child in ast.walk(ast.parse(inline_helper_defs[h_name])):
            if isinstance(child, ast.Name):
                referenced_names.add(child.id)

    extra_imports = []
    if volume == 2 and "_table" in used_inline_helpers:
        extra_imports.append("from pathlib import Path")
    for name in sorted(referenced_names):
        if name in import_map and name not in {
            "np",
            "plt",
            "matplotlib",
            "Path",
            "csv",
            "json",
        }:
            stmt = import_map[name]
            if stmt not in extra_imports:
                extra_imports.append(stmt)

    # Build the clean imports cell
    import_lines = [
        "import numpy as np",
        "import matplotlib.pyplot as plt",
        "import pandas as pd",
        "from IPython.display import display",
        *extra_imports,
        "",
        'plt.rcParams["figure.dpi"] = 120',
        'pd.set_option("display.max_columns", None)',
        'pd.set_option("display.width", 120)',
    ]

    # Build helpers cell (display + volume's tiny check/plot helpers)
    helper_blocks = [DISPLAY_HELPERS] + [
        inline_helper_defs[n] for n in used_inline_helpers
    ]
    helpers_code = "\n\n\n".join(helper_blocks)

    # Build core chapter cell (math helpers + runner + clean run_experiment wrapper)
    core_blocks = [
        source_segment(source, top_funcs[n]) for n in [*math_helper_names, runner_name]
    ]

    label = f"V{volume}-{chapter:02d}"
    defaults_repr = repr(spec["parameters"])

    if volume == 1:
        wrapper = f'''DEFAULT_PARAMS = {defaults_repr}


def run_experiment(seed=0, **overrides):
    p = {{**DEFAULT_PARAMS, **overrides}}
    unknown = set(p) - set(DEFAULT_PARAMS)
    if unknown:
        raise ValueError(f"未知参数: {{sorted(unknown)}}")
    result = {runner_name}(np.random.default_rng(seed), None, p)
    return dict(lab_id="{label}", title={spec["title"]!r}, seed=seed, parameters=p, **result)'''
    elif volume == 2:
        out_expr = 'Path("_mem")' if "_table" in used_inline_helpers else "None"
        wrapper = f'''DEFAULT_PARAMS = {defaults_repr}


def run_experiment(seed=0, **overrides):
    p = {{**DEFAULT_PARAMS, **overrides}}
    unknown = set(p) - set(DEFAULT_PARAMS)
    if unknown:
        raise ValueError(f"未知参数: {{sorted(unknown)}}")
    result = {runner_name}(np.random.default_rng(seed), {out_expr}, p)
    return dict(lab_id="{label}", title={spec["title"]!r}, seed=seed, parameters=p, **result)'''
    elif volume == 3:
        low, high = module._BOUNDS[chapter - 1]
        param_key = next(iter(spec["parameters"]))
        param_kind = type(spec["parameters"][param_key]).__name__
        wrapper = f'''DEFAULT_PARAMS = {defaults_repr}
PARAM_BOUNDS = ({low!r}, {high!r})


def run_experiment(seed=0, **overrides):
    p = {{**DEFAULT_PARAMS, **overrides}}
    unknown = set(p) - set(DEFAULT_PARAMS)
    if unknown:
        raise ValueError(f"未知参数: {{sorted(unknown)}}")
    val = p["{param_key}"]
    lo, hi = PARAM_BOUNDS
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(val) or not lo <= val <= hi:
        raise ValueError(f"{param_key} 必须在 [{{lo}}, {{hi}}] 内")
    if {param_kind} is int and val != int(val):
        raise ValueError("{param_key} 必须是整数")
    p["{param_key}"] = {param_kind}(val)
    metrics, checks, scope = {runner_name}(np.random.default_rng(seed), p, None)
    return dict(lab_id="{label}", title={spec["title"]!r}, seed=seed, parameters=p, metrics=metrics, checks=checks, scope=scope)'''
    else:
        wrapper = f'''DEFAULT_PARAMS = {defaults_repr}


def run_experiment(seed=0, **overrides):
    p = {{**DEFAULT_PARAMS, **overrides}}
    unknown = set(p) - set(DEFAULT_PARAMS)
    if unknown:
        raise ValueError(f"未知参数: {{sorted(unknown)}}")
    metrics, checks, fig, scope = {runner_name}(np.random.default_rng(seed), *p.values())
    plt.show()
    return dict(lab_id="{label}", title={spec["title"]!r}, seed=seed, parameters=p, metrics=metrics, checks=checks, scope=scope)'''

    core_blocks.append(wrapper)
    core_code = "\n\n\n".join(core_blocks)
    core_lines = len(core_code.splitlines())

    return {
        "imports_code": "\n".join(import_lines),
        "helpers_code": helpers_code,
        "core_code": core_code,
        "core_lines": core_lines,
        "runner_name": runner_name,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
    }


def format_tasks_table(coverage: list[dict]) -> str:
    lines = [
        "| 任务 | 类型 | 原书小节 | 动手操作 | 观察与验收要点 |",
        "|---|---|---|---|---|",
    ]
    for c in coverage:
        tid = c["task_id"].split("-")[-1]
        level = c["evidence_level"]
        sec = c["section"].replace("|", "\\|")
        action = c["action"].replace("|", "\\|")
        obs = c["observable"].replace("|", "\\|")
        acc = c["acceptance"].replace("|", "\\|")
        lines.append(
            f"| **{tid}** | `{level}` | {sec} | {action} | 观察：{obs}。验收：{acc} |"
        )
    return "\n".join(lines)


def chapter_notebook(
    volume: int, chapter: int, lesson: str, solution: str, coverage: list[dict]
) -> tuple[dict, dict]:
    module = importlib.import_module(f"experiments.volume{volume}")
    spec = module.REGISTRY[chapter]
    label = f"V{volume}-{chapter:02d}"

    found = re.search(r"--set\s+([\w_]+)=([^\s`]+)", lesson)
    if not found:
        raise ValueError(f"No documented single-parameter intervention: {label}")
    key, raw = found.groups()
    variant = {key: json.loads(raw)}
    if key not in spec["parameters"]:
        raise ValueError(f"Undeclared parameter in {label}: {key}")
    if variant[key] == spec["parameters"][key]:
        raise ValueError(f"Variant must change the parameter: {label}")

    preamble, h2_sections = split_h2_sections(lesson)
    pred_text = clean_prose(h2_sections[0][1]) if len(h2_sections) > 0 else ""
    setup_text = clean_prose(h2_sections[1][1]) if len(h2_sections) > 1 else ""
    sec4_heading = h2_sections[3][0] if len(h2_sections) > 3 else "独立复算与故障定位"
    sec4_raw = h2_sections[3][1] if len(h2_sections) > 3 else ""

    snippets = re.findall(r"```python\s*\n(.*?)```", sec4_raw, re.S)
    sec4_prose = clean_prose(re.sub(r"```python\s*\n.*?```", "", sec4_raw, flags=re.S))

    solution_body = re.sub(r"^# [^\n]*?\bV[1-4]-\d{2}\b[^\n]*\n+", "", solution.strip())
    theory = ROOT / "docs" / "principles.json"
    principle = json.loads(theory.read_text()).get(label, "") if theory.exists() else ""

    extracted = extract_chapter_code(volume, chapter, module, spec)

    # Cell 0: Title + Core Problem + First-Principles Summary
    header_parts = [
        f"# {label} · {spec['title']}",
        f"**第 {volume} 卷 · {VOLUMES[volume]} ｜ 建议 {spec['minutes']} 分钟 ｜ 纯 CPU**",
        f"> {spec['description']}",
    ]
    if preamble:
        header_parts.append(preamble)
    header_parts.append(
        f"[全书入口](https://github.com/{REPOSITORY}/tree/{BRANCH}/{PREFIX}) · "
        f"[在 Colab 打开]({colab(f'V{volume}_{chapter:02d}.ipynb')})"
    )
    if principle:
        header_parts.append(f"---\n\n### 第一性原理速读\n\n{principle}")
    if pred_text:
        header_parts.append(f"### 核心问题\n\n{pred_text}")

    cells = [md("\n\n".join(header_parts))]

    # Section 1: Pre-run prediction
    cells.append(
        md(
            f"## 1. 先写下预测（运行代码前）\n\n"
            f"默认基线参数为 `{spec['parameters']}`，单变量干预为 `{variant}`（`{key}: {spec['parameters'][key]} → {variant[key]}`）。\n"
            f"运行下方代码前，先用三句话写下你的预期：\n"
            f"1. 改变 `{key}` 会直接影响方程中的哪一项状态或算子？\n"
            f"2. 预期哪几个核心指标或曲线位置会如何变化？\n"
            f"3. 看到什么结果会推翻你的解释？"
        )
    )
    cells.append(
        code(
            'prediction = """\n'
            f"1. 机制：改变 {key} ({spec['parameters'][key]} -> {variant[key]}) 预计会影响 ___\n"
            "2. 方向：核心指标预计会 ___\n"
            "3. 反证条件：若观察到 ___，说明我的解释需要修正。\n"
            '"""\n'
            "print(prediction.strip())"
        )
    )

    # Minimal Imports
    cells.append(code(extracted["imports_code"]))

    # Section 2: Readable, directly editable chapter code
    cells.append(
        md(
            f"## 2. 核心实验实现（可直接阅读与修改）\n\n"
            f"下面两格分别是轻量显示/检查工具，以及本章的核心实现 `{extracted['runner_name']}`（共约 {extracted['core_lines']} 行，无隐藏模块）。\n"
            f"若想修改噪声分布、更新顺序或损失定义，直接编辑核心函数格并重新运行即可。"
        )
    )
    cells.append(code(extracted["helpers_code"]))
    cells.append(code(extracted["core_code"]))

    # Section 3: Baseline
    baseline_md = f"## 3. 基线实验：`{spec['parameters']}`\n\n先对照检查表中的实测与参照值，再结合图像与指标表验证你的机制理解。"
    if setup_text:
        # Filter out pure CLI-invocation sentences while keeping substantive setup notes
        kept_paras = [
            para
            for para in setup_text.split("\n\n")
            if not re.search(
                r"从实验包根目录执行下列两行|命令从实战目录运行|以下两条命令|执行以下两行",
                para,
            )
        ]
        if kept_paras:
            baseline_md += "\n\n" + "\n\n".join(kept_paras)
    cells.append(md(baseline_md))
    cells.append(
        code(
            "SEED = 0\n"
            f"BASELINE_PARAMS = {spec['parameters']!r}\n\n"
            "baseline = run_experiment(seed=SEED, **BASELINE_PARAMS)\n"
            'show_results(baseline, title="Baseline")'
        )
    )

    # Section 4: Single-variable intervention
    cells.append(
        md(
            f"## 4. 单变量干预：`{key}: {spec['parameters'][key]} → {variant[key]}`\n\n"
            f"保持种子和其余参数不变，只改变 `{key}`。对比基线与干预的图像及指标差异——变化不必是「更好」，关键是用方程解释为何变化。"
        )
    )
    cells.append(
        code(
            f"INTERVENTION = {variant!r}\n\n"
            "variant = run_experiment(seed=SEED, **{**BASELINE_PARAMS, **INTERVENTION})\n"
            'show_results(variant, title="Intervention")\n'
            "compare_results(baseline, variant)"
        )
    )

    # Section 5: Independent calculation / domain reflection
    if sec4_prose or snippets:
        cells.append(
            md(
                f"## 5. {sec4_heading}\n\n{sec4_prose}"
                if sec4_prose
                else f"## 5. {sec4_heading}"
            )
        )
        for snippet in snippets:
            cells.append(code(snippet.strip()))
        next_sec = 6
    else:
        next_sec = 5

    # Section 6: Section-by-section tasks table + interactive sandbox
    cells.append(
        md(
            f"## {next_sec}. 逐节练习任务（对应原书小节）\n\n"
            "下表与原书二级小节一一对应（`mechanism` 机制核验、`failure` 故障反例、`transfer_design` 迁移设计、`reflection` 推导复盘），"
            "可直接在下一格修改参数做对照实验：\n\n" + format_tasks_table(coverage)
        )
    )
    cells.append(
        code(
            "# 练习沙盒：按上方逐节任务自由修改参数或种子进行验证\n"
            f"custom_params = {{**BASELINE_PARAMS, {key!r}: {variant[key]!r}}}\n"
            "custom = run_experiment(seed=SEED, **custom_params)\n"
            'print("自定义运行通过检查:", sum(c["passed"] for c in custom["checks"]), "/", len(custom["checks"]))'
        )
    )

    # Section 7: Reference answers + Bibliography
    refs = read_references(volume, chapter)
    closing = (
        f"## {next_sec + 1}. 参考解答与原始文献\n\n"
        "<details>\n"
        "<summary>完成判断后点击展开参考解答与适用边界</summary>\n\n"
        f"{solution_body}\n\n"
        "</details>"
    )
    if refs:
        closing += "\n\n### 原始研究与文档\n\n" + "\n\n".join(refs)
    cells.append(md(closing))

    metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
        "colab": {
            "name": f"{label} {spec['title']}",
            "provenance": [],
            "toc_visible": True,
        },
        "training_science": {
            "lab_id": label,
            "volume": volume,
            "chapter": chapter,
            "section_tasks": len(coverage),
            "source_sha256": extracted["source_sha256"],
            "baseline_seed": 0,
            "documented_intervention": variant,
        },
    }
    nb = make_notebook(cells, metadata, label)
    return nb, variant


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--volume", type=int, choices=[1, 2, 3, 4])
    args = parser.parse_args()

    source_chapters = json.loads((ROOT / "docs/source_chapters.json").read_text())
    all_coverage = []
    index = []
    variants = {}

    for volume in [args.volume] if args.volume else range(1, 5):
        lessons = split_chapters(ROOT / f"manual/volume{volume}_labs.md")
        answers = split_chapters(ROOT / f"manual/volume{volume}_solutions.md")
        cov = json.loads((ROOT / f"manual/coverage_v{volume}.json").read_text())
        expected = [
            (c["number"], s)
            for c in source_chapters[str(volume)]
            for s in c["sections"]
        ]
        got = [(c["chapter"], c["section"]) for c in cov]
        if got != expected:
            raise ValueError(
                f"Coverage is not an exact ordered match in volume {volume}"
            )
        if len({c["task_id"] for c in cov}) != len(cov):
            raise ValueError("Duplicate task IDs")
        all_coverage.extend(cov)

        module = importlib.import_module(f"experiments.volume{volume}")
        for chapter, spec in module.REGISTRY.items():
            label = f"V{volume}-{chapter:02d}"
            tasks = [c for c in cov if c["chapter"] == chapter]
            nb, variant = chapter_notebook(
                volume, chapter, lessons[label], answers[label], tasks
            )
            filename = f"V{volume}_{chapter:02d}.ipynb"
            write_notebook(nb, ROOT / "notebooks" / filename)
            variants[label] = variant
            index.append(
                dict(
                    lab_id=label,
                    title=spec["title"],
                    file=filename,
                    tasks=len(tasks),
                    minutes=spec["minutes"],
                    colab=colab(filename),
                )
            )

    if not args.volume:
        (ROOT / "docs/notebook_index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n"
        )
        (ROOT / "docs/documented_variants.json").write_text(
            json.dumps(variants, ensure_ascii=False, indent=2) + "\n"
        )
        (ROOT / "docs/coverage.json").write_text(
            json.dumps(all_coverage, ensure_ascii=False, indent=2) + "\n"
        )
        with (ROOT / "docs/coverage.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_coverage[0]))
            writer.writeheader()
            writer.writerows(all_coverage)
    print(
        f"Built {len(index)} clean notebooks and audited {len(all_coverage)} section tasks"
    )


if __name__ == "__main__":
    main()

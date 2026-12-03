#!/usr/bin/env python3
r"""Audit an already built revision and refresh its machine-readable metadata.

The default is read-only. Add --write only after reviewing the printed audit.
This tool does not compile PDFs, render pages, verify literature, run numerical
experiments, or modify manuscript/reference/README files. It preserves the
original experiment report and checks its script hashes instead of rerunning it.

Example (from the source-package root):
  python tools/update_revision_metadata.py --revision-date 2026-11-25 \
    --revision-topic '第14章：异常样本如何累积成训练故障' \
    --targets 1 complete stability --chapters 14
Repeat with --write to save metadata. Optional --qa-root points to a directory
containing vol1/checks.json, complete/checks.json, and stability/checks.json
generated separately by inspect_pdf.py; matching render reports are recorded,
but visual review is never asserted by this tool.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TypedDict

import pymupdf


class PdfAudit(TypedDict):
    file: str
    sha256: str
    pages: int
    bookmarks: int
    link_annotations: int
    internal_links: int
    external_links: int
    invalid_internal_links: list[dict[str, int | None]]
    invalid_bookmarks: list[list]
    out_of_page_boxes: list[dict[str, int | str | list[float]]]
    empty_text_pages: list[int]
    replacement_character_pages: list[int]
    text_character_counts: list[int]
    visual_review_performed_by_this_tool: bool


CITE = re.compile(r"\[(V[1-4][A-Z0-9]+)\]")
IMAGE = re.compile(r"!\[[^\]]*\]\(([^\s)]+)")
EXERCISE = re.compile(
    r"^\*\*(?:(?:习题|练习|问题)[0-9一二三四五六七八九十]|题目[。:：])", re.M
)
PDF_NAMES = {
    "1": "Vol1_Optimization_Dynamics_DeepDive.pdf",
    "2": "Vol2_Loss_Landscapes_and_EoS_DeepDive.pdf",
    "3": "Vol3_Signal_Propagation_and_Capacity_DeepDive.pdf",
    "4": "Vol4_Generalization_RL_and_CrossDomain_DeepDive.pdf",
    "complete": "Deep_Learning_Training_Science_Complete.pdf",
    "stability": "Training_Stability_First_Principles.pdf",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def target_folder(target: str) -> str:
    return "vol" + target if target.isdigit() else target


class Snapshot:
    """Retain the exact bytes read and detect edits made during the audit."""

    def __init__(self, root: Path):
        self.root = root
        self.data: dict[Path, bytes] = {}

    def read_bytes(self, path: Path) -> bytes:
        path = path.resolve()
        if path not in self.data:
            self.data[path] = path.read_bytes()
        return self.data[path]

    def text(self, path: Path) -> str:
        return self.read_bytes(path).decode("utf-8")

    def json(self, path: Path):
        return json.loads(self.text(path))

    def name(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.root))
        except ValueError:
            return str(path.resolve())

    def hashes(self) -> dict[str, str]:
        return {self.name(p): digest(data) for p, data in sorted(self.data.items())}

    def changed(self) -> list[str]:
        return [
            self.name(p)
            for p, data in self.data.items()
            if not p.is_file() or p.read_bytes() != data
        ]


def scan_manuscripts(root, snap, old_audit, errors):
    old = {item["volume"]: item for item in old_audit}
    audit, texts = [], {}
    for number in range(1, 5):
        folder = root / f"vol{number}"
        text = snap.text(folder / "manuscript.md")
        refs = snap.json(folder / "references.json")
        if not isinstance(refs, dict):
            raise ValueError(f"vol{number}/references.json must be an object")
        images = IMAGE.findall(text)
        missing_images = []
        for image in images:
            if re.match(r"https?://", image):
                errors.append(
                    f"vol{number}: external image is not a packaged local asset: {image}"
                )
            elif not (folder / image).is_file():
                missing_images.append(image)
            else:
                snap.read_bytes(folder / image)
        item = dict(old.get(number, {}))
        item.update(
            volume=number,
            han_characters=len(re.findall(r"[\u4e00-\u9fff]", text)),
            source_characters=len(text),
            chapters=len(re.findall(r"^# 第\d+章(?=\s|$)", text, re.M)),
            exercises=len(EXERCISE.findall(text)),
            figures=len(images),
            reference_entries=len(refs),
            missing_references=sorted(set(CITE.findall(text)) - set(refs)),
            missing_images=missing_images,
            math_display_delimiters=text.count("$$"),
        )
        for field in ("missing_references", "missing_images"):
            if item[field]:
                errors.append(f"vol{number}: {field}: {item[field]}")
        if item["math_display_delimiters"] % 2:
            errors.append(f"vol{number}: unmatched display-math delimiter count")
        audit.append(item)
        texts[number] = text
    return audit, texts


def scan_pdf(path, snap):
    data = snap.read_bytes(path)
    report = PdfAudit(
        file=path.name,
        sha256=digest(data),
        pages=0,
        bookmarks=0,
        link_annotations=0,
        internal_links=0,
        external_links=0,
        invalid_internal_links=[],
        invalid_bookmarks=[],
        out_of_page_boxes=[],
        empty_text_pages=[],
        replacement_character_pages=[],
        text_character_counts=[],
        visual_review_performed_by_this_tool=False,
    )
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        report["pages"] = len(doc)
        toc = doc.get_toc()
        report["bookmarks"] = len(toc)
        report["invalid_bookmarks"] = [
            item for item in toc if not 1 <= item[2] <= len(doc)
        ]
        for number, page in enumerate(doc.pages(), 1):
            text = page.get_text()
            report["text_character_counts"].append(len(text.strip()))
            if not text.strip():
                report["empty_text_pages"].append(number)
            if "\ufffd" in text:
                report["replacement_character_pages"].append(number)
            for link in page.get_links():
                report["link_annotations"] += 1
                if link["kind"] == pymupdf.LINK_GOTO:
                    report["internal_links"] += 1
                    if not 0 <= link.get("page", -1) < len(doc):
                        report["invalid_internal_links"].append(
                            {"page": number, "destination_page_index": link.get("page")}
                        )
                elif link["kind"] == pymupdf.LINK_URI:
                    report["external_links"] += 1
            for block in page.get_text("blocks"):
                box = pymupdf.Rect(block[:4])
                if (
                    box.x0 < -1
                    or box.y0 < -1
                    or box.x1 > page.rect.width + 1
                    or box.y1 > page.rect.height + 1
                ):
                    report["out_of_page_boxes"].append(
                        {
                            "page": number,
                            "box": [box.x0, box.y0, box.x1, box.y1],
                            "text": str(block[4])[:100],
                        }
                    )
    return report


def load_builder(root, snap):
    path = root / "rebuild_book.py"
    snap.read_bytes(path)
    # Importing only exposes pure composition helpers; build() is never called.
    # Disable .pyc output to keep the default invocation strictly read-only.
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("book_revision_builder", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load the book builder from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def check_build(target, root, snap, builder, report, errors, warnings):
    folder = root / "build" / target_folder(target)
    expected_text, expected_refs = builder.prepare_text(target)
    if snap.text(folder / "manuscript.md") != expected_text:
        errors.append(
            f"{target}: built Markdown does not match current editable source"
        )
    if snap.json(folder / "references.json") != expected_refs:
        errors.append(f"{target}: built bibliography does not match current source")
    if snap.text(folder / "cover.tex") != builder.cover(target):
        errors.append(f"{target}: built cover does not match current builder")
    for name in ("manuscript.tex", "preamble.tex"):
        snap.read_bytes(folder / name)
    if digest(snap.read_bytes(folder / "manuscript.pdf")) != report["sha256"]:
        errors.append(f"{target}: delivered PDF differs from the compiled PDF")
    log = snap.text(folder / "build-pass3.log")
    report.update(
        compile_overfull_count=log.count("Overfull"),
        compile_missing_character_count=log.count("Missing character"),
        compile_underfull_count=log.count("Underfull"),
        compile_undefined_reference_count=len(
            re.findall(
                r"(?:Reference .* undefined|There were undefined references)", log
            )
        ),
        bibliography_entries=len(expected_refs),
        build_log_sha256=digest(snap.read_bytes(folder / "build-pass3.log")),
    )
    pages = re.search(r"Output written on manuscript\.pdf \((\d+) pages?", log)
    if pages is None or int(pages[1]) != report["pages"]:
        errors.append(
            f"{target}: final compile log lacks a matching successful page count"
        )
    for name in (
        "compile_overfull_count",
        "compile_missing_character_count",
        "compile_undefined_reference_count",
    ):
        if report[name]:
            errors.append(f"{target}: {name}={report[name]}")
    if report["compile_underfull_count"]:
        warnings.append(
            f"{target}: {report['compile_underfull_count']} underfull warnings; inspect layout"
        )
    # Content checks above survive archive restoration. This additional timestamp
    # check detects generated TeX changed after its PDF was compiled in this run.
    pdf_time = (folder / "manuscript.pdf").stat().st_mtime
    for name in ("manuscript.md", "manuscript.tex", "cover.tex", "preamble.tex"):
        if (folder / name).stat().st_mtime > pdf_time + 2:
            errors.append(f"{target}: {name} is newer than the compiled PDF")


def retained_experiments(root, snap, errors):
    path = root / "verification/experiment_verification.json"
    original = snap.json(path)
    verified, mismatched = [], []
    for item in original["results"]:
        script = root / item["script"]
        if (
            not script.is_file()
            or digest(snap.read_bytes(script)) != item["script_sha256"]
        ):
            mismatched.append(item["name"])
        else:
            verified.append(item["name"])
        if not (root / item["log"]).is_file():
            errors.append(f"retained experiment log missing: {item['log']}")
        else:
            snap.read_bytes(root / item["log"])
    if mismatched:
        errors.append(
            "retained experiment script hashes changed: " + ", ".join(mismatched)
        )
    return {
        "original_report": "verification/experiment_verification.json",
        "original_report_sha256": digest(snap.read_bytes(path)),
        "original_executed_utc": original["executed_utc"],
        "original_evidence": original.get("evidence"),
        "recorded_results": len(original["results"]),
        "recorded_passes": sum(
            item["return_code"] == 0 for item in original["results"]
        ),
        "unchanged_script_hashes_verified": verified,
        "changed_or_missing_scripts": mismatched,
        "new_experiments_run_by_this_tool": 0,
        "original_report_modified_by_this_tool": False,
    }


def chapter_details(text, chapters, errors):
    result = []
    for number in chapters:
        match = re.search(rf"^# 第{number}章(?=\s|$).*?(?=^# |\Z)", text, re.M | re.S)
        if not match:
            errors.append(f"revision chapter {number} is missing from vol1")
            continue
        chapter = match[0].strip()
        result.append(
            {
                "volume": 1,
                "chapter": number,
                "title": chapter.splitlines()[0][2:],
                "han_characters": len(re.findall(r"[\u4e00-\u9fff]", chapter)),
                "sections": len(re.findall(r"^## ", chapter, re.M)),
                "source_keys": sorted(set(CITE.findall(chapter))),
            }
        )
    return result


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=list(PDF_NAMES),
        default=["1", "complete", "stability"],
    )
    parser.add_argument("--revision-date", type=date.fromisoformat, required=True)
    parser.add_argument("--revision-topic", required=True)
    parser.add_argument(
        "--chapters",
        nargs="+",
        type=int,
        default=[14],
        help="First-volume chapters to describe in this revision report",
    )
    parser.add_argument(
        "--qa-root",
        type=Path,
        help="Optional parent directory of inspect_pdf.py target folders",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write only metadata, and only if every blocking check passes",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    args.targets = list(dict.fromkeys(args.targets))
    snap = Snapshot(root)
    errors, warnings = [], []
    now = datetime.now(timezone.utc).isoformat()
    verification = root / "verification"
    statistics = snap.json(verification / "book_statistics.json")
    old_audit = snap.json(verification / "manuscript_audit.json")
    audit, texts = scan_manuscripts(root, snap, old_audit, errors)
    builder = load_builder(root, snap)
    # Capture shared source inputs used by the combined text before composition.
    for path in sorted((root / "shared").glob("*.md")):
        snap.read_bytes(path)
    experiments = retained_experiments(root, snap, errors)
    chapters = chapter_details(texts[1], args.chapters, errors)
    reports, updated = {}, {}
    old_pdfs = {item["file"]: item for item in statistics["pdfs"]}
    summary_fields = (
        "file",
        "sha256",
        "pages",
        "bookmarks",
        "link_annotations",
        "compile_overfull_count",
        "compile_missing_character_count",
        "compile_underfull_count",
    )
    for target in args.targets:
        report = scan_pdf(root / "pdf" / PDF_NAMES[target], snap)
        check_build(target, root, snap, builder, report, errors, warnings)
        for field in (
            "invalid_internal_links",
            "invalid_bookmarks",
            "out_of_page_boxes",
            "empty_text_pages",
            "replacement_character_pages",
        ):
            if report[field]:
                errors.append(
                    f"{target}: {field} contains {len(report[field])} entries"
                )
        if args.qa_root:
            checks = args.qa_root / target_folder(target) / "checks.json"
            rendered = snap.json(checks)
            if rendered["sha256"] != report["sha256"]:
                errors.append(f"{target}: render report is for a different PDF")
            else:
                report["render_dpi"] = rendered["render_dpi"]
                report["matching_render_report_sha256"] = digest(
                    snap.read_bytes(checks)
                )
        report["audited_utc"] = now
        reports[target_folder(target)] = report
        updated[report["file"]] = {key: report[key] for key in summary_fields}
    for filename, old in old_pdfs.items():
        if filename not in updated:
            if digest(snap.read_bytes(root / "pdf" / filename)) != old["sha256"]:
                errors.append(
                    f"{filename}: PDF changed but its target was not selected for audit"
                )
    # Global totals must describe the current combined source even for a partial
    # audit; refuse stale combined bibliography data instead of silently reusing it.
    combined_text, combined_refs = builder.prepare_text("complete")
    if snap.text(root / "build/complete/manuscript.md") != combined_text:
        errors.append(
            "complete: rebuild the combined book before refreshing global totals"
        )
    if snap.json(root / "build/complete/references.json") != combined_refs:
        errors.append("complete: combined bibliography is stale")
    integrated = snap.text(root / "shared/research_index.md")
    statistics.update(
        metadata_updated_utc=now,
        revision_date=args.revision_date.isoformat(),
        revision_topic=args.revision_topic,
        chapters=sum(item["chapters"] for item in audit),
        volume_exercises=sum(item["exercises"] for item in audit),
        integrated_exercises=len(re.findall(r"^## 综合练习", integrated, re.M)),
        figures=sum(item["figures"] for item in audit),
        volume_body_han_characters=sum(item["han_characters"] for item in audit),
        combined_bibliography_entries=len(combined_refs),
        experiments_passed=experiments["recorded_passes"],
        experiments_passed_scope="Retained original execution report; no experiments run by this metadata tool.",
        unchanged_experiments_reexecuted_in_this_revision=False,
    )
    statistics["total_exercises"] = (
        statistics["volume_exercises"] + statistics["integrated_exercises"]
    )
    statistics["pdfs"] = [
        updated.pop(item["file"], item) for item in statistics["pdfs"]
    ]
    statistics["pdfs"].extend(updated.values())
    changed = snap.changed()
    if changed:
        errors.append(
            "inputs changed while auditing; rerun after editing stops: "
            + ", ".join(changed)
        )
    revision = dict(
        revision_date=args.revision_date.isoformat(),
        revision_topic=args.revision_topic,
        audited_utc=now,
        audited_targets=args.targets,
        chapters=chapters,
        retained_experiment_evidence=experiments,
        automated_checks_only=True,
        visual_review_performed_by_this_tool=False,
        literature_verification_performed_by_this_tool=False,
        exercise_counting_rule="Numbered bold 习题/练习/问题 markers and bold 题目 markers; shared 综合练习 headings.",
        source_hashes=snap.hashes(),
        errors=errors,
        warnings=warnings,
        timestamp_note="Existing packaged_utc and source_check_date are preserved; this tool does not package files or recheck sources.",
    )
    outputs = {
        verification / "manuscript_audit.json": audit,
        verification / "book_statistics.json": statistics,
        verification
        / f"metadata_revision_{args.revision_date.isoformat()}.json": revision,
        **{
            verification / "pdf" / f"{target}.json": report
            for target, report in reports.items()
        },
    }
    if args.write and not errors:
        for path, content in outputs.items():
            write_json(path, content)
    print(
        json.dumps(
            {
                "mode": "write" if args.write else "read-only preview",
                "status": "blocked" if errors else "passed",
                "metadata_written": bool(args.write and not errors),
                "metadata_paths": [snap.name(path) for path in outputs],
                "chapters": statistics["chapters"],
                "volume_body_han_characters": statistics["volume_body_han_characters"],
                "total_exercises": statistics["total_exercises"],
                "combined_bibliography_entries": statistics[
                    "combined_bibliography_entries"
                ],
                "pdfs_audited": [
                    {key: report[key] for key in summary_fields}
                    for report in reports.values()
                ],
                "revision_chapters": chapters,
                "retained_experiment_evidence": experiments,
                "errors": errors,
                "warnings": warnings,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 2 if errors else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Metadata audit/update failed: {error}", file=sys.stderr)
        raise SystemExit(2)

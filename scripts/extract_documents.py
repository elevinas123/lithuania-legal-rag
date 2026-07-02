#!/usr/bin/env python3
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pdfplumber
from pypdf import PdfReader
from docx import Document


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/raw/tar-priedai"
DEFAULT_OUTPUT = ROOT / "data/extracted"
DEFAULT_MANIFEST = ROOT / "metadata/download_manifest.csv"
DEFAULT_BIN = Path("/Users/elvinas/.cache/codex-runtimes/codex-primary-runtime/dependencies/bin")


@dataclass
class Tooling:
    pdftoppm: str | None
    pdfinfo: str | None
    tesseract: str | None
    tessdata_dir: str | None


def find_tool(name: str, extra_bin: Path | None = None) -> str | None:
    if extra_bin:
        candidate = extra_bin / name
        if candidate.exists():
            return str(candidate)
    return shutil.which(name)


def iter_files(input_dir: Path, limit: int | None = None) -> list[Path]:
    files = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file()
        and not path.name.endswith(".part")
        and path.suffix.lower() in {".pdf", ".docx"}
    )
    return files[:limit] if limit else files


def iter_file_list(path: Path, limit: int | None = None) -> list[Path]:
    files = []
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                value = row.get("source_path") or row.get("path")
                if value:
                    files.append(Path(value))
    else:
        with path.open(encoding="utf-8") as handle:
            files = [Path(line.strip()) for line in handle if line.strip()]
    return files[:limit] if limit else files


def stable_id(path: Path) -> str:
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
    return f"{path.stem[:80]}_{digest}"


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def text_stats(text: str) -> dict[str, Any]:
    chars = len(text)
    letters = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    words = re.findall(r"\w+", text, flags=re.UNICODE)
    return {
        "chars": chars,
        "letters": letters,
        "digits": digits,
        "words": len(words),
        "alnum_ratio": round((letters + digits) / chars, 3) if chars else 0,
    }


def markdown_table(table: list[list[Any]]) -> str:
    rows = []
    for raw_row in table:
        row = [clean_text(str(cell or "")).replace("\n", " ") for cell in raw_row]
        rows.append(row)
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    header = rows[0]
    body = rows[1:]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


def run_ocr_page(
    pdf_path: Path,
    page_number: int,
    tooling: Tooling,
    lang: str,
    dpi: int,
    timeout: int,
) -> tuple[str, str | None]:
    if not tooling.pdftoppm or not tooling.tesseract:
        return "", "OCR tools unavailable"

    with tempfile.TemporaryDirectory(prefix="legal-rag-ocr-") as tmp:
        prefix = Path(tmp) / "page"
        render_cmd = [
            tooling.pdftoppm,
            "-f",
            str(page_number),
            "-l",
            str(page_number),
            "-r",
            str(dpi),
            "-png",
            str(pdf_path),
            str(prefix),
        ]
        try:
            render = subprocess.run(render_cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "", f"pdftoppm timed out after {timeout}s"
        if render.returncode != 0:
            return "", f"pdftoppm failed: {render.stderr.strip()[:400]}"

        images = sorted(Path(tmp).glob("page-*.png"))
        if not images:
            return "", "pdftoppm produced no image"

        ocr_cmd = [tooling.tesseract, str(images[0]), "stdout", "-l", lang, "--psm", "6"]
        if tooling.tessdata_dir:
            ocr_cmd.extend(["--tessdata-dir", tooling.tessdata_dir])
        try:
            ocr = subprocess.run(ocr_cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "", f"tesseract timed out after {timeout}s"
        if ocr.returncode != 0:
            return "", f"tesseract failed: {ocr.stderr.strip()[:400]}"
        return clean_text(ocr.stdout), None


def extract_pdf(
    path: Path,
    out_base: Path,
    tooling: Tooling,
    ocr_mode: str,
    ocr_lang: str,
    ocr_dpi: int,
    ocr_timeout: int,
    max_pages: int | None,
    max_ocr_pages: int | None,
    pdf_engine: str,
    tables: str,
) -> dict[str, Any]:
    pages = []
    errors = []
    started = time.time()

    if pdf_engine == "pypdf":
        try:
            reader = PdfReader(path)
            total_pages = len(reader.pages)
            pages_to_process = reader.pages[:max_pages] if max_pages else reader.pages
            if max_pages and total_pages > max_pages:
                errors.append(
                    {
                        "stage": "page_limit",
                        "error": f"processed first {max_pages} of {total_pages} pages",
                    }
                )
            ocr_pages_attempted = 0
            for index, page in enumerate(pages_to_process, start=1):
                native_text = clean_text(page.extract_text() or "")
                native_stats = text_stats(native_text)
                should_ocr = ocr_mode == "always" or (
                    ocr_mode == "auto"
                    and (
                        native_stats["chars"] < 250
                        or native_stats["words"] < 25
                        or native_stats["alnum_ratio"] < 0.45
                    )
                )
                ocr_text = ""
                if should_ocr and (max_ocr_pages is None or ocr_pages_attempted < max_ocr_pages):
                    ocr_pages_attempted += 1
                    ocr_text, ocr_error = run_ocr_page(
                        path,
                        index,
                        tooling,
                        ocr_lang,
                        ocr_dpi,
                        ocr_timeout,
                    )
                    if ocr_error:
                        errors.append({"page": index, "stage": "ocr", "error": ocr_error})
                elif should_ocr and max_ocr_pages is not None:
                    errors.append(
                        {
                            "page": index,
                            "stage": "ocr_limit",
                            "error": f"skipped OCR after {max_ocr_pages} pages",
                        }
                    )

                if ocr_text and len(ocr_text) > max(100, len(native_text) * 1.25):
                    chosen_text = ocr_text
                    extraction_method = "ocr"
                else:
                    chosen_text = native_text
                    extraction_method = "pypdf"

                pages.append(
                    {
                        "source_path": str(path),
                        "source_type": "pdf",
                        "page_number": index,
                        "page_count": total_pages,
                        "text": chosen_text,
                        "native_chars": native_stats["chars"],
                        "ocr_chars": len(ocr_text),
                        "table_count": 0,
                        "extraction_method": extraction_method,
                        "quality": score_page(chosen_text),
                    }
                )
        except Exception as exc:
            errors.append({"stage": "open_pdf_pypdf", "error": repr(exc)})

        report = build_report(path, "pdf", pages, errors, started)
        write_outputs(out_base, pages, report)
        return report

    try:
        with pdfplumber.open(path) as pdf:
            total_pages = len(pdf.pages)
            ocr_pages_attempted = 0
            pages_to_process = pdf.pages[:max_pages] if max_pages else pdf.pages
            if max_pages and total_pages > max_pages:
                errors.append(
                    {
                        "stage": "page_limit",
                        "error": f"processed first {max_pages} of {total_pages} pages",
                    }
                )
            for page in pages_to_process:
                page_number = page.page_number
                native_text = clean_text(page.extract_text(x_tolerance=1, y_tolerance=3) or "")
                native_stats = text_stats(native_text)

                table_blocks = []
                if tables != "off":
                    try:
                        for table in page.extract_tables() or []:
                            block = markdown_table(table)
                            if block:
                                table_blocks.append(block)
                    except Exception as exc:
                        errors.append({"page": page_number, "stage": "tables", "error": repr(exc)})

                should_ocr = ocr_mode == "always" or (
                    ocr_mode == "auto"
                    and (
                        native_stats["chars"] < 250
                        or native_stats["words"] < 25
                        or native_stats["alnum_ratio"] < 0.45
                    )
                )
                ocr_text = ""
                ocr_error = None
                if should_ocr and (max_ocr_pages is None or ocr_pages_attempted < max_ocr_pages):
                    ocr_pages_attempted += 1
                    ocr_text, ocr_error = run_ocr_page(
                        path,
                        page_number,
                        tooling,
                        ocr_lang,
                        ocr_dpi,
                        ocr_timeout,
                    )
                    if ocr_error:
                        errors.append({"page": page_number, "stage": "ocr", "error": ocr_error})
                elif should_ocr and max_ocr_pages is not None:
                    errors.append(
                        {
                            "page": page_number,
                            "stage": "ocr_limit",
                            "error": f"skipped OCR after {max_ocr_pages} pages",
                        }
                    )

                if ocr_text and len(ocr_text) > max(100, len(native_text) * 1.25):
                    chosen_text = ocr_text
                    extraction_method = "ocr"
                else:
                    chosen_text = native_text
                    extraction_method = "native"

                if table_blocks:
                    chosen_text = clean_text(chosen_text + "\n\n" + "\n\n".join(table_blocks))

                page_record = {
                    "source_path": str(path),
                    "source_type": "pdf",
                    "page_number": page_number,
                    "page_count": total_pages,
                    "text": chosen_text,
                    "native_chars": native_stats["chars"],
                    "ocr_chars": len(ocr_text),
                    "table_count": len(table_blocks),
                    "extraction_method": extraction_method,
                    "quality": score_page(chosen_text),
                }
                pages.append(page_record)
    except Exception as exc:
        errors.append({"stage": "open_pdf", "error": repr(exc)})

    report = build_report(path, "pdf", pages, errors, started)
    write_outputs(out_base, pages, report)
    return report


def extract_docx(path: Path, out_base: Path) -> dict[str, Any]:
    started = time.time()
    errors = []
    pages = []
    try:
        doc = Document(path)
        chunks = []
        for para in doc.paragraphs:
            text = clean_text(para.text)
            if text:
                chunks.append(text)
        for table in doc.tables:
            table_rows = [[cell.text for cell in row.cells] for row in table.rows]
            block = markdown_table(table_rows)
            if block:
                chunks.append(block)
        text = clean_text("\n\n".join(chunks))
        pages.append(
            {
                "source_path": str(path),
                "source_type": "docx",
                "page_number": 1,
                "page_count": 1,
                "text": text,
                "native_chars": len(text),
                "ocr_chars": 0,
                "table_count": len(doc.tables),
                "extraction_method": "docx",
                "quality": score_page(text),
            }
        )
    except Exception as exc:
        errors.append({"stage": "open_docx", "error": repr(exc)})

    report = build_report(path, "docx", pages, errors, started)
    write_outputs(out_base, pages, report)
    return report


def score_page(text: str) -> dict[str, Any]:
    stats = text_stats(text)
    suspicious = (
        stats["chars"] < 250
        or stats["words"] < 25
        or stats["alnum_ratio"] < 0.35
    )
    return {
        **stats,
        "suspicious": suspicious,
    }


def build_report(
    path: Path,
    source_type: str,
    pages: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    started: float,
) -> dict[str, Any]:
    total_chars = sum(len(page.get("text") or "") for page in pages)
    suspicious_pages = sum(1 for page in pages if page["quality"]["suspicious"])
    ocr_pages = sum(1 for page in pages if page.get("extraction_method") == "ocr")
    native_pages = sum(1 for page in pages if page.get("extraction_method") == "native")
    return {
        "source_path": str(path),
        "source_type": source_type,
        "file_size": path.stat().st_size if path.exists() else 0,
        "page_count": len(pages),
        "total_chars": total_chars,
        "suspicious_pages": suspicious_pages,
        "ocr_pages": ocr_pages,
        "native_pages": native_pages,
        "errors": errors,
        "elapsed_seconds": round(time.time() - started, 3),
    }


def write_outputs(out_base: Path, pages: list[dict[str, Any]], report: dict[str, Any]):
    out_base.parent.mkdir(parents=True, exist_ok=True)
    pages_path = out_base.with_suffix(".pages.jsonl")
    text_path = out_base.with_suffix(".txt")
    report_path = out_base.with_suffix(".report.json")

    with pages_path.open("w", encoding="utf-8") as handle:
        for page in pages:
            handle.write(json.dumps(page, ensure_ascii=False) + "\n")

    text = "\n\n".join(page.get("text") or "" for page in pages if page.get("text"))
    text_path.write_text(text, encoding="utf-8")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["path"]: row for row in csv.DictReader(handle) if row.get("status") == "ok"}


def process_one(path: Path, args: argparse.Namespace, tooling: Tooling) -> dict[str, Any]:
    relative = path.relative_to(args.input)
    out_base = args.output / relative.parent / stable_id(path)
    report_path = out_base.with_suffix(".report.json")
    if report_path.exists() and not args.force:
        return json.loads(report_path.read_text(encoding="utf-8"))

    if path.suffix.lower() == ".pdf":
        return extract_pdf(
            path,
            out_base,
            tooling,
            args.ocr,
            args.ocr_lang,
            args.ocr_dpi,
            args.ocr_timeout,
            args.max_pages,
            args.max_ocr_pages,
            args.pdf_engine,
            args.tables,
        )
    if path.suffix.lower() == ".docx":
        return extract_docx(path, out_base)
    return {
        "source_path": str(path),
        "source_type": path.suffix.lower().lstrip("."),
        "errors": [{"stage": "dispatch", "error": "unsupported extension"}],
    }


def append_jsonl(path: Path, obj: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--file-list", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--ocr", choices=["off", "auto", "always"], default="auto")
    parser.add_argument("--ocr-lang", default="lit+eng")
    parser.add_argument("--ocr-dpi", type=int, default=200)
    parser.add_argument("--ocr-timeout", type=int, default=45)
    parser.add_argument("--max-pages", type=int)
    parser.add_argument("--max-ocr-pages", type=int)
    parser.add_argument("--pdf-engine", choices=["pypdf", "pdfplumber"], default="pypdf")
    parser.add_argument("--tables", choices=["off", "on"], default="off")
    parser.add_argument("--tessdata-dir", type=Path, default=ROOT / "vendor/tessdata")
    parser.add_argument("--codex-bin", type=Path, default=DEFAULT_BIN)
    args = parser.parse_args()

    tooling = Tooling(
        pdftoppm=find_tool("pdftoppm", args.codex_bin),
        pdfinfo=find_tool("pdfinfo", args.codex_bin),
        tesseract=find_tool("tesseract"),
        tessdata_dir=str(args.tessdata_dir) if args.tessdata_dir.exists() else None,
    )

    files = iter_file_list(args.file_list, args.limit) if args.file_list else iter_files(args.input, args.limit)
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "extraction_summary.jsonl"
    if args.force and summary_path.exists():
        summary_path.unlink()

    print(f"Input files: {len(files)}", flush=True)
    print(f"Output: {args.output}", flush=True)
    print(f"Tools: {tooling}", flush=True)
    if args.ocr != "off" and not tooling.tessdata_dir:
        print("Warning: no project tessdata directory found; OCR may only support system languages.", flush=True)

    started = time.time()
    processed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_one, path, args, tooling): path for path in files}
        for future in concurrent.futures.as_completed(futures):
            path = futures[future]
            try:
                report = future.result()
            except Exception as exc:
                report = {"source_path": str(path), "errors": [{"stage": "worker", "error": repr(exc)}]}
            append_jsonl(summary_path, report)
            processed += 1
            if processed % 25 == 0 or processed == len(files):
                chars = report.get("total_chars", 0)
                errors = len(report.get("errors") or [])
                print(f"[{processed}/{len(files)}] chars={chars} errors={errors} {path.name}", flush=True)

    print(f"Done in {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/extracted-fast"
DEFAULT_OUTPUT = ROOT / "data/chunks/chunks.jsonl"
DEFAULT_SUMMARY = ROOT / "metadata/chunk_summary.json"


def normalize(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_paragraphs(text: str) -> list[str]:
    parts = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if len(parts) <= 1:
        parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def hard_split(text: str, size: int, overlap: int) -> Iterable[str]:
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        yield text[start:end].strip()
        if end == len(text):
            break
        start = max(end - overlap, start + 1)


def chunk_page(text: str, max_chars: int, overlap: int) -> Iterable[str]:
    text = normalize(text)
    if not text:
        return

    current = ""
    for para in split_paragraphs(text):
        if len(para) > max_chars:
            if current:
                yield current.strip()
                current = ""
            yield from hard_split(para, max_chars, overlap)
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                yield current.strip()
            current = para

    if current:
        yield current.strip()


def page_records(input_dir: Path):
    for path in sorted(input_dir.rglob("*.pages.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield path, json.loads(line)


def chunk_id(source_path: str, page_number: int, index: int, text: str) -> str:
    digest = hashlib.sha1(f"{source_path}:{page_number}:{index}:{text[:200]}".encode("utf-8")).hexdigest()
    return digest[:20]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--max-chars", type=int, default=3500)
    parser.add_argument("--overlap", type=int, default=350)
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--include-suspicious", action="store_true")
    parser.add_argument("--csv", type=Path, default=ROOT / "data/chunks/chunks.csv")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        "pages_seen": 0,
        "pages_used": 0,
        "pages_skipped_empty": 0,
        "pages_skipped_suspicious": 0,
        "chunks": 0,
        "chars": 0,
        "source_docs": set(),
        "source_types": {},
    }

    with args.output.open("w", encoding="utf-8") as jsonl:
        csv_handle = args.csv.open("w", newline="", encoding="utf-8") if args.csv else None
        writer = None
        if csv_handle:
            writer = csv.DictWriter(
                csv_handle,
                fieldnames=[
                    "chunk_id",
                    "source_path",
                    "source_type",
                    "page_number",
                    "page_count",
                    "chunk_index",
                    "chars",
                    "text",
                ],
            )
            writer.writeheader()

        try:
            for pages_path, page in page_records(args.input):
                stats["pages_seen"] += 1
                text = normalize(page.get("text") or "")
                if not text:
                    stats["pages_skipped_empty"] += 1
                    continue
                if page.get("quality", {}).get("suspicious") and not args.include_suspicious:
                    stats["pages_skipped_suspicious"] += 1
                    continue

                page_chunks = [
                    chunk
                    for chunk in chunk_page(text, args.max_chars, args.overlap)
                    if len(chunk) >= args.min_chars
                ]
                if not page_chunks:
                    stats["pages_skipped_empty"] += 1
                    continue

                stats["pages_used"] += 1
                source_path = page.get("source_path", "")
                source_type = page.get("source_type", "")
                stats["source_docs"].add(source_path)
                stats["source_types"][source_type] = stats["source_types"].get(source_type, 0) + 1

                for index, chunk in enumerate(page_chunks):
                    record = {
                        "chunk_id": chunk_id(source_path, page.get("page_number", 0), index, chunk),
                        "source_path": source_path,
                        "source_type": source_type,
                        "page_number": page.get("page_number"),
                        "page_count": page.get("page_count"),
                        "chunk_index": index,
                        "chars": len(chunk),
                        "text": chunk,
                    }
                    jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if writer:
                        writer.writerow(record)
                    stats["chunks"] += 1
                    stats["chars"] += len(chunk)
        finally:
            if csv_handle:
                csv_handle.close()

    summary = {
        **{k: v for k, v in stats.items() if k != "source_docs"},
        "source_docs": len(stats["source_docs"]),
        "avg_chars_per_chunk": round(stats["chars"] / stats["chunks"], 1) if stats["chunks"] else 0,
        "max_chars": args.max_chars,
        "overlap": args.overlap,
        "min_chars": args.min_chars,
        "include_suspicious": args.include_suspicious,
        "output": str(args.output),
        "csv": str(args.csv) if args.csv else None,
    }
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

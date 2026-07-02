#!/usr/bin/env python3
import argparse
import json
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data/legal_chunks.sqlite"
DEFAULT_OUT = ROOT / "metadata/eval_seed_large.json"


def digit_ratio(text: str) -> float:
    return sum(ch.isdigit() for ch in text) / max(len(text), 1)


def weird_ratio(text: str) -> float:
    normal = sum(ch.isalnum() or ch.isspace() or ch in ".,;:!?%-+/=()[]{}\"'„“”–-" for ch in text)
    return 1 - (normal / max(len(text), 1))


def row_to_case(row: sqlite3.Row, bucket: str) -> dict:
    text = row["text_clean"]
    excerpt = re.sub(r"\s+", " ", text).strip()[:1400]
    return {
        "chunk_id": row["chunk_id"],
        "source_path": row["source_path"],
        "source_name": Path(row["source_path"]).name,
        "source_type": row["source_type"],
        "page_number": row["page_number"],
        "chunk_index": row["chunk_index"],
        "chars": row["chars"],
        "bucket": bucket,
        "signals": {
            "digit_ratio": round(digit_ratio(text), 3),
            "weird_ratio": round(weird_ratio(text), 3),
            "has_table_markers": bool(re.search(r"\b(Eil|Nr|lentel|skilt|stulp|forma)\b", text, re.I)),
            "has_formula_markers": any(mark in text for mark in ["=", "×", "∑", "kWh", "MWh", "proc."]),
            "deep_page": bool(row["page_number"] and row["page_number"] >= 20),
        },
        "text_excerpt": excerpt,
    }


def sample_bucket(rows: list[sqlite3.Row], bucket: str, count: int, rng: random.Random) -> list[dict]:
    pool = rows[:]
    rng.shuffle(pool)
    return [row_to_case(row, bucket) for row in pool[:count]]


def add_unique(selected: list[dict], candidates: list[dict], max_per_doc: int) -> None:
    seen = {item["chunk_id"] for item in selected}
    per_doc = Counter(item["source_path"] for item in selected)
    for item in candidates:
        if item["chunk_id"] in seen:
            continue
        if per_doc[item["source_path"]] >= max_per_doc:
            continue
        selected.append(item)
        seen.add(item["chunk_id"])
        per_doc[item["source_path"]] += 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--target", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20260702)
    parser.add_argument("--max-per-doc", type=int, default=2)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout = 10000")
    rows = con.execute(
        """
        SELECT chunk_id, source_path, source_type, page_number, chunk_index, chars, text_clean
        FROM chunks
        WHERE chars >= 350
        """
    ).fetchall()

    buckets: list[tuple[str, list[sqlite3.Row], int]] = [
        ("pdf_random", [r for r in rows if r["source_type"] == "pdf"], 35),
        ("docx_random", [r for r in rows if r["source_type"] == "docx"], 30),
        (
            "table_or_form",
            [
                r
                for r in rows
                if re.search(r"\b(Eil|Nr|lentel|skilt|forma|pildyti|stulp)\b", r["text_clean"], re.I)
                or digit_ratio(r["text_clean"]) > 0.12
            ],
            35,
        ),
        (
            "formula_or_units",
            [
                r
                for r in rows
                if any(mark in r["text_clean"] for mark in ["=", "×", "∑", "kWh", "MWh", "proc.", "Eur", "MW"])
            ],
            25,
        ),
        ("deep_page", [r for r in rows if r["page_number"] and r["page_number"] >= 20], 30),
        (
            "ugly_or_map",
            [
                r
                for r in rows
                if weird_ratio(r["text_clean"]) > 0.04
                or re.search(r"(br[ėe]žin|žem[ėe]lap|koordina|schema|planas|priedas)", Path(r["source_path"]).name, re.I)
            ],
            35,
        ),
    ]

    selected: list[dict] = []
    for bucket, bucket_rows, count in buckets:
        add_unique(selected, sample_bucket(bucket_rows, bucket, count, rng), args.max_per_doc)

    if len(selected) < args.target:
        add_unique(selected, sample_bucket(rows, "backfill_random", args.target * 2, rng), args.max_per_doc)

    selected = selected[: args.target]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "cases": len(selected)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

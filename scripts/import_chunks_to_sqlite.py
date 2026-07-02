#!/usr/bin/env python3
import argparse
import json
import re
import sqlite3
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS = ROOT / "data/chunks/chunks.jsonl"
DEFAULT_DB = ROOT / "data/legal_chunks.sqlite"


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ")
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def create_schema(con: sqlite3.Connection):
    con.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;

        DROP TABLE IF EXISTS chunks_fts;
        DROP TABLE IF EXISTS chunks;
        DROP TABLE IF EXISTS documents;
        DROP TABLE IF EXISTS import_meta;

        CREATE TABLE import_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE documents (
            id INTEGER PRIMARY KEY,
            source_path TEXT NOT NULL UNIQUE,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            char_count INTEGER NOT NULL DEFAULT 0,
            min_page INTEGER,
            max_page INTEGER
        );

        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY,
            chunk_id TEXT NOT NULL UNIQUE,
            document_id INTEGER NOT NULL REFERENCES documents(id),
            source_path TEXT NOT NULL,
            source_type TEXT NOT NULL,
            page_number INTEGER,
            page_count INTEGER,
            chunk_index INTEGER NOT NULL,
            chars INTEGER NOT NULL,
            text_raw TEXT NOT NULL,
            text_clean TEXT NOT NULL
        );

        CREATE INDEX idx_chunks_document_id ON chunks(document_id);
        CREATE INDEX idx_chunks_source_type ON chunks(source_type);
        CREATE INDEX idx_chunks_page ON chunks(document_id, page_number);
        CREATE INDEX idx_documents_source_type ON documents(source_type);

        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            chunk_id UNINDEXED,
            source_path UNINDEXED,
            source_type UNINDEXED,
            page_number UNINDEXED,
            text_clean,
            tokenize = 'unicode61 remove_diacritics 0'
        );
        """
    )


def get_document_id(con: sqlite3.Connection, cache: dict[str, int], row: dict) -> int:
    source_path = row["source_path"]
    if source_path in cache:
        return cache[source_path]

    source_name = Path(source_path).name
    con.execute(
        """
        INSERT OR IGNORE INTO documents (source_path, source_name, source_type)
        VALUES (?, ?, ?)
        """,
        (source_path, source_name, row["source_type"]),
    )
    doc_id = con.execute(
        "SELECT id FROM documents WHERE source_path = ?",
        (source_path,),
    ).fetchone()[0]
    cache[source_path] = doc_id
    return doc_id


def import_chunks(chunks_path: Path, db_path: Path, batch_size: int):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = sqlite3.connect(db_path)
    create_schema(con)
    doc_cache: dict[str, int] = {}
    pending_chunks = []
    pending_fts = []
    total = 0

    with chunks_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = get_document_id(con, doc_cache, row)
            text_raw = row["text"]
            text_clean = clean_text(text_raw)
            pending_chunks.append(
                (
                    row["chunk_id"],
                    doc_id,
                    row["source_path"],
                    row["source_type"],
                    row.get("page_number"),
                    row.get("page_count"),
                    row["chunk_index"],
                    len(text_clean),
                    text_raw,
                    text_clean,
                )
            )
            pending_fts.append(
                (
                    row["chunk_id"],
                    row["source_path"],
                    row["source_type"],
                    row.get("page_number"),
                    text_clean,
                )
            )
            total += 1

            if len(pending_chunks) >= batch_size:
                flush(con, pending_chunks, pending_fts)
                pending_chunks.clear()
                pending_fts.clear()

    if pending_chunks:
        flush(con, pending_chunks, pending_fts)

    con.executescript(
        """
        UPDATE documents
        SET
            chunk_count = (
                SELECT COUNT(*) FROM chunks WHERE chunks.document_id = documents.id
            ),
            char_count = (
                SELECT COALESCE(SUM(chars), 0) FROM chunks WHERE chunks.document_id = documents.id
            ),
            min_page = (
                SELECT MIN(page_number) FROM chunks WHERE chunks.document_id = documents.id
            ),
            max_page = (
                SELECT MAX(page_number) FROM chunks WHERE chunks.document_id = documents.id
            );
        """
    )
    con.execute("INSERT INTO import_meta VALUES (?, ?)", ("chunks_path", str(chunks_path)))
    con.execute("INSERT INTO import_meta VALUES (?, ?)", ("chunk_count", str(total)))
    con.execute("ANALYZE")
    con.commit()
    con.execute("VACUUM")
    return con


def flush(con: sqlite3.Connection, chunks: list[tuple], fts: list[tuple]):
    con.executemany(
        """
        INSERT INTO chunks (
            chunk_id, document_id, source_path, source_type, page_number, page_count,
            chunk_index, chars, text_raw, text_clean
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        chunks,
    )
    con.executemany(
        """
        INSERT INTO chunks_fts (chunk_id, source_path, source_type, page_number, text_clean)
        VALUES (?, ?, ?, ?, ?)
        """,
        fts,
    )
    con.commit()


def print_summary(con: sqlite3.Connection, db_path: Path):
    rows = {
        "documents": con.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
        "chunks": con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
        "chars": con.execute("SELECT SUM(chars) FROM chunks").fetchone()[0],
        "db_size": db_path.stat().st_size,
    }
    print(json.dumps(rows, indent=2))
    print("By source type:")
    for source_type, docs, chunks, chars in con.execute(
        """
        SELECT d.source_type, COUNT(DISTINCT d.id), COUNT(c.id), SUM(c.chars)
        FROM documents d
        JOIN chunks c ON c.document_id = d.id
        GROUP BY d.source_type
        ORDER BY d.source_type
        """
    ):
        print(f"  {source_type}: docs={docs} chunks={chunks} chars={chars}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()

    con = import_chunks(args.chunks, args.db, args.batch_size)
    print_summary(con, args.db)
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

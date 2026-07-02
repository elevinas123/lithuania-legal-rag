#!/usr/bin/env python3
import argparse
import array
import json
import math
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data/legal_chunks.sqlite"
DEFAULT_MODEL = "bge-m3"
DEFAULT_OLLAMA_URL = "http://localhost:11434"


def create_schema(con: sqlite3.Connection):
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS embedding_runs (
            id INTEGER PRIMARY KEY,
            model TEXT NOT NULL,
            dimensions INTEGER NOT NULL,
            normalized INTEGER NOT NULL,
            started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            finished_at TEXT,
            chunk_count INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS chunk_embeddings (
            chunk_id TEXT NOT NULL,
            model TEXT NOT NULL,
            dimensions INTEGER NOT NULL,
            normalized INTEGER NOT NULL,
            embedding BLOB NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (chunk_id, model),
            FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id)
        );

        CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_model
        ON chunk_embeddings(model);
        """
    )
    con.commit()


def ollama_embed(base_url: str, model: str, texts: list[str], timeout: int) -> list[list[float]]:
    body = json.dumps({"model": model, "input": texts}).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/embed",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    embeddings = payload.get("embeddings")
    if not embeddings or len(embeddings) != len(texts):
        raise RuntimeError(f"Unexpected Ollama response keys={list(payload.keys())}")
    return embeddings


def normalize_vector(values: list[float]) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm
    return vector.astype(np.float32, copy=False)


def vector_blob(vector: np.ndarray) -> bytes:
    return vector.astype("<f4", copy=False).tobytes()


def fetch_pending(con: sqlite3.Connection, model: str, limit: int | None) -> list[tuple[str, str]]:
    sql = """
        SELECT c.chunk_id, c.text_clean
        FROM chunks c
        LEFT JOIN chunk_embeddings e
            ON e.chunk_id = c.chunk_id AND e.model = ?
        WHERE e.chunk_id IS NULL
        ORDER BY c.id
    """
    if limit:
        sql += " LIMIT ?"
        return list(con.execute(sql, (model, limit)))
    return list(con.execute(sql, (model,)))


def batched(rows: list[tuple[str, str]], size: int):
    for index in range(0, len(rows), size):
        yield rows[index : index + size]


def insert_embeddings(
    con: sqlite3.Connection,
    model: str,
    rows: list[tuple[str, str]],
    embeddings: list[list[float]],
) -> int:
    payload = []
    dimensions = None
    for (chunk_id, _text), embedding in zip(rows, embeddings):
        vector = normalize_vector(embedding)
        dimensions = int(vector.shape[0])
        payload.append((chunk_id, model, dimensions, 1, vector_blob(vector)))

    con.executemany(
        """
        INSERT OR REPLACE INTO chunk_embeddings
            (chunk_id, model, dimensions, normalized, embedding)
        VALUES (?, ?, ?, ?, ?)
        """,
        payload,
    )
    con.commit()
    return dimensions or 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--sleep", type=float, default=0.0)
    args = parser.parse_args()

    con = sqlite3.connect(args.db)
    create_schema(con)
    pending = fetch_pending(con, args.model, args.limit)
    total_pending = len(pending)
    existing = con.execute(
        "SELECT COUNT(*) FROM chunk_embeddings WHERE model = ?",
        (args.model,),
    ).fetchone()[0]

    print(f"Model: {args.model}")
    print(f"Existing embeddings: {existing}")
    print(f"Pending this run: {total_pending}")
    if not pending:
        return 0

    run_id = con.execute(
        "INSERT INTO embedding_runs (model, dimensions, normalized) VALUES (?, ?, ?)",
        (args.model, 0, 1),
    ).lastrowid
    con.commit()

    started = time.time()
    embedded = 0
    dimensions = 0
    for batch_number, batch in enumerate(batched(pending, args.batch_size), start=1):
        texts = [text for _chunk_id, text in batch]
        try:
            embeddings = ollama_embed(args.ollama_url, args.model, texts, args.timeout)
        except Exception as exc:
            if len(batch) == 1:
                raise
            print(f"Batch {batch_number} failed with {type(exc).__name__}; retrying one by one")
            for single in batch:
                single_embeddings = ollama_embed(args.ollama_url, args.model, [single[1]], args.timeout)
                dimensions = insert_embeddings(con, args.model, [single], single_embeddings)
                embedded += 1
            continue

        dimensions = insert_embeddings(con, args.model, batch, embeddings)
        embedded += len(batch)
        elapsed = max(time.time() - started, 0.001)
        rate = embedded / elapsed
        print(
            f"[{embedded}/{total_pending}] dim={dimensions} "
            f"rate={rate:.2f} chunks/s elapsed={elapsed:.1f}s",
            flush=True,
        )
        if args.sleep:
            time.sleep(args.sleep)

    con.execute(
        """
        UPDATE embedding_runs
        SET dimensions = ?, finished_at = CURRENT_TIMESTAMP, chunk_count = ?
        WHERE id = ?
        """,
        (dimensions, embedded, run_id),
    )
    con.commit()
    print(f"Done: embedded={embedded}, dimensions={dimensions}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

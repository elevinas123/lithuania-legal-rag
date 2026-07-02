#!/usr/bin/env python3
import argparse
import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data/legal_chunks.sqlite"
DEFAULT_ENV = ROOT / ".env"
DEFAULT_MODEL = "voyage-4"
DEFAULT_API_URL = "https://api.voyageai.com/v1/embeddings"


def load_env(path: Path):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def create_schema(con: sqlite3.Connection):
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS embedding_runs (
            id INTEGER PRIMARY KEY,
            provider TEXT,
            model TEXT NOT NULL,
            model_key TEXT,
            dimensions INTEGER NOT NULL,
            normalized INTEGER NOT NULL,
            input_type TEXT,
            started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            finished_at TEXT,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            total_tokens INTEGER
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
    ensure_column(con, "embedding_runs", "provider", "TEXT")
    ensure_column(con, "embedding_runs", "model_key", "TEXT")
    ensure_column(con, "embedding_runs", "input_type", "TEXT")
    ensure_column(con, "embedding_runs", "total_tokens", "INTEGER")
    con.commit()


def ensure_column(con: sqlite3.Connection, table: str, column: str, column_type: str):
    columns = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
    if column not in columns:
        con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")


def model_key(model: str, input_type: str, output_dimension: int | None, output_dtype: str) -> str:
    dim = output_dimension if output_dimension else "default"
    return f"voyage:{model}:input={input_type}:dim={dim}:dtype={output_dtype}"


def fetch_pending(con: sqlite3.Connection, key: str, limit: int | None) -> list[tuple[str, str]]:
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
        return list(con.execute(sql, (key, limit)))
    return list(con.execute(sql, (key,)))


def batched(rows: list[tuple[str, str]], size: int):
    for index in range(0, len(rows), size):
        yield rows[index : index + size]


def estimate_tokens(text: str) -> int:
    # Conservative-ish for Lithuanian/legal text without needing a tokenizer.
    words = len(re.findall(r"\S+", text))
    return max(1, int(words * 1.6) + 8)


def token_aware_batches(rows: list[tuple[str, str]], max_items: int, max_tokens: int):
    batch = []
    tokens = 0
    for row in rows:
        row_tokens = estimate_tokens(row[1])
        if batch and (len(batch) >= max_items or tokens + row_tokens > max_tokens):
            yield batch
            batch = []
            tokens = 0
        batch.append(row)
        tokens += row_tokens
    if batch:
        yield batch


def voyage_embed(
    api_key: str,
    api_url: str,
    model: str,
    texts: list[str],
    input_type: str,
    output_dimension: int | None,
    output_dtype: str,
    timeout: int,
) -> tuple[list[list[float]], int]:
    payload = {
        "input": texts,
        "model": model,
        "input_type": input_type,
        "truncation": True,
        "output_dtype": output_dtype,
    }
    if output_dimension:
        payload["output_dimension"] = output_dimension
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        api_url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Voyage HTTP {exc.code}: {detail[:500]}") from exc

    data = result.get("data") or []
    embeddings = [item["embedding"] for item in sorted(data, key=lambda item: item.get("index", 0))]
    if len(embeddings) != len(texts):
        raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(embeddings)}")
    usage = result.get("usage") or {}
    return embeddings, int(usage.get("total_tokens") or 0)


def normalize_vector(values: list[float]) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm
    return vector.astype("<f4", copy=False)


def insert_embeddings(
    con: sqlite3.Connection,
    key: str,
    rows: list[tuple[str, str]],
    embeddings: list[list[float]],
) -> int:
    payload = []
    dimensions = 0
    for (chunk_id, _text), embedding in zip(rows, embeddings):
        vector = normalize_vector(embedding)
        dimensions = int(vector.shape[0])
        payload.append((chunk_id, key, dimensions, 1, vector.tobytes()))
    con.executemany(
        """
        INSERT OR REPLACE INTO chunk_embeddings
            (chunk_id, model, dimensions, normalized, embedding)
        VALUES (?, ?, ?, ?, ?)
        """,
        payload,
    )
    con.commit()
    return dimensions


def embed_and_insert_batch(
    con: sqlite3.Connection,
    api_key: str,
    args: argparse.Namespace,
    key: str,
    batch: list[tuple[str, str]],
) -> tuple[int, int, int]:
    texts = [text for _chunk_id, text in batch]
    try:
        embeddings, tokens = voyage_embed(
            api_key,
            args.api_url,
            args.model,
            texts,
            args.input_type,
            args.output_dimension,
            args.output_dtype,
            args.timeout,
        )
        dimensions = insert_embeddings(con, key, batch, embeddings)
        return len(batch), tokens, dimensions
    except RuntimeError as exc:
        message = str(exc)
        if "TOO_MANY_TOKENS_IN_BATCH" not in message or len(batch) == 1:
            raise
        midpoint = len(batch) // 2
        print(f"Splitting oversized batch of {len(batch)} into {midpoint} + {len(batch) - midpoint}", flush=True)
        left = embed_and_insert_batch(con, api_key, args, key, batch[:midpoint])
        right = embed_and_insert_batch(con, api_key, args, key, batch[midpoint:])
        return left[0] + right[0], left[1] + right[1], right[2] or left[2]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--env", type=Path, default=DEFAULT_ENV)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--input-type", choices=["document", "query"], default="document")
    parser.add_argument("--output-dimension", type=int, default=1024)
    parser.add_argument("--output-dtype", default="float")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-batch-tokens", type=int, default=300000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--sleep", type=float, default=0.0)
    args = parser.parse_args()

    load_env(args.env)
    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        raise SystemExit("VOYAGE_API_KEY missing. Put it in .env or environment.")

    key = model_key(args.model, args.input_type, args.output_dimension, args.output_dtype)
    con = sqlite3.connect(args.db)
    create_schema(con)
    pending = fetch_pending(con, key, args.limit)
    existing = con.execute("SELECT COUNT(*) FROM chunk_embeddings WHERE model = ?", (key,)).fetchone()[0]

    print(f"Provider: voyage")
    print(f"Model: {args.model}")
    print(f"Stored model key: {key}")
    print(f"Existing embeddings: {existing}")
    print(f"Pending this run: {len(pending)}")
    if not pending:
        return 0

    run_id = con.execute(
        """
        INSERT INTO embedding_runs
            (provider, model, model_key, dimensions, normalized, input_type)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("voyage", args.model, key, args.output_dimension or 0, 1, args.input_type),
    ).lastrowid
    con.commit()

    started = time.time()
    embedded = 0
    token_total = 0
    dimensions = args.output_dimension or 0
    batches = token_aware_batches(pending, args.batch_size, args.max_batch_tokens)
    for batch_number, batch in enumerate(batches, start=1):
        count, tokens, dimensions = embed_and_insert_batch(con, api_key, args, key, batch)
        embedded += count
        token_total += tokens
        elapsed = max(time.time() - started, 0.001)
        print(
            f"[{embedded}/{len(pending)}] dim={dimensions} "
            f"tokens={token_total} rate={embedded / elapsed:.2f} chunks/s elapsed={elapsed:.1f}s",
            flush=True,
        )
        if args.sleep:
            time.sleep(args.sleep)

    con.execute(
        """
        UPDATE embedding_runs
        SET dimensions = ?, finished_at = CURRENT_TIMESTAMP, chunk_count = ?, total_tokens = ?
        WHERE id = ?
        """,
        (dimensions, embedded, token_total, run_id),
    )
    con.commit()
    print(f"Done: embedded={embedded}, dimensions={dimensions}, total_tokens={token_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

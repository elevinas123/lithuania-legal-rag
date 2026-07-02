#!/usr/bin/env python3
import argparse
import json
import os
import sqlite3
import urllib.request
from pathlib import Path

import numpy as np

from embed_chunks_voyage import DEFAULT_API_URL, DEFAULT_DB, DEFAULT_ENV, load_env, model_key


def embed_query(api_key: str, api_url: str, model: str, query: str, output_dimension: int, timeout: int) -> np.ndarray:
    payload = {
        "input": query,
        "model": model,
        "input_type": "query",
        "truncation": True,
        "output_dimension": output_dimension,
        "output_dtype": "float",
    }
    request = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    vector = np.asarray(result["data"][0]["embedding"], dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


def blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--env", type=Path, default=DEFAULT_ENV)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--model", default="voyage-4")
    parser.add_argument("--output-dimension", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    load_env(args.env)
    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        raise SystemExit("VOYAGE_API_KEY missing")

    key = model_key(args.model, "document", args.output_dimension, "float")
    query_vector = embed_query(api_key, args.api_url, args.model, args.query, args.output_dimension, args.timeout)
    con = sqlite3.connect(args.db)
    rows = list(
        con.execute(
            """
            SELECT e.chunk_id, e.embedding, c.source_path, c.source_type,
                   c.page_number, c.text_clean
            FROM chunk_embeddings e
            JOIN chunks c ON c.chunk_id = e.chunk_id
            WHERE e.model = ?
            """,
            (key,),
        )
    )
    scored = []
    for chunk_id, blob, source_path, source_type, page_number, text in rows:
        score = float(np.dot(query_vector, blob_to_vector(blob)))
        scored.append((score, chunk_id, source_path, source_type, page_number, text))
    scored.sort(reverse=True, key=lambda row: row[0])

    for rank, (score, chunk_id, source_path, source_type, page_number, text) in enumerate(scored[: args.top_k], start=1):
        print(f"\n#{rank} score={score:.4f} {source_type} page={page_number}")
        print(source_path)
        print(text[:700].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

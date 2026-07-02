#!/usr/bin/env python3
import argparse
import json
import sqlite3
import urllib.request
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data/legal_chunks.sqlite"


def ollama_embed(base_url: str, model: str, text: str, timeout: int) -> np.ndarray:
    body = json.dumps({"model": model, "input": text}).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/embed",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    vector = np.asarray(payload["embeddings"][0], dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


def blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--model", default="bge-m3")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    query_vector = ollama_embed(args.ollama_url, args.model, args.query, args.timeout)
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
            (args.model,),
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

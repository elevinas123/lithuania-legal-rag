#!/usr/bin/env python3
import argparse
import json
import math
import os
import re
import sqlite3
import sys
import urllib.request
from pathlib import Path

import numpy as np

from embed_chunks_voyage import DEFAULT_API_URL, DEFAULT_DB, DEFAULT_ENV, load_env, model_key


def embed_query(api_key: str, api_url: str, model: str, query: str, output_dimension: int, timeout: int) -> np.ndarray:
    body = json.dumps(
        {
            "input": query,
            "model": model,
            "input_type": "query",
            "truncation": True,
            "output_dimension": output_dimension,
            "output_dtype": "float",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as res:
        payload = json.loads(res.read().decode("utf-8"))
    vec = np.asarray(payload["data"][0]["embedding"], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else vec


def blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4")


def semantic_results(con: sqlite3.Connection, query_vector: np.ndarray, key: str, limit: int) -> list[dict]:
    rows = con.execute(
        """
        SELECT e.chunk_id, e.embedding, c.source_path, c.source_type,
               c.page_number, c.chunk_index, c.text_clean
        FROM chunk_embeddings e
        JOIN chunks c ON c.chunk_id = e.chunk_id
        WHERE e.model = ?
        """,
        (key,),
    )
    scored = []
    for chunk_id, blob, source_path, source_type, page_number, chunk_index, text in rows:
        score = float(np.dot(query_vector, blob_to_vector(blob)))
        scored.append(
            {
                "chunk_id": chunk_id,
                "source_path": source_path,
                "source_type": source_type,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "text": text,
                "semantic_score": score,
                "fts_score": None,
            }
        )
    scored.sort(key=lambda item: item["semantic_score"], reverse=True)
    return scored[:limit]


def fts_query(query: str) -> str:
    terms = re.findall(r"[\wąčęėįšųūžĄČĘĖĮŠŲŪŽ]+", query, flags=re.UNICODE)
    terms = [term for term in terms if len(term) >= 3]
    return " OR ".join(terms[:16]) or query


def fts_results(con: sqlite3.Connection, query: str, limit: int) -> list[dict]:
    match = fts_query(query)
    try:
        rows = con.execute(
            """
            SELECT c.chunk_id, c.source_path, c.source_type, c.page_number,
                   c.chunk_index, c.text_clean, bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (match, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        return []

    results = []
    for chunk_id, source_path, source_type, page_number, chunk_index, text, rank in rows:
        results.append(
            {
                "chunk_id": chunk_id,
                "source_path": source_path,
                "source_type": source_type,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "text": text,
                "semantic_score": None,
                "fts_score": float(-rank),
            }
        )
    return results


def normalize(values: list[float]) -> dict[int, float]:
    if not values:
        return {}
    lo = min(values)
    hi = max(values)
    if math.isclose(lo, hi):
        return {i: 1.0 for i in range(len(values))}
    return {i: (value - lo) / (hi - lo) for i, value in enumerate(values)}


def merge_results(semantic: list[dict], fts: list[dict], semantic_weight: float, fts_weight: float, top_k: int) -> list[dict]:
    merged: dict[str, dict] = {}
    sem_norm = normalize([item["semantic_score"] for item in semantic])
    fts_norm = normalize([item["fts_score"] for item in fts])

    for index, item in enumerate(semantic):
        target = merged.setdefault(item["chunk_id"], {**item, "semantic_norm": 0.0, "fts_norm": 0.0})
        target["semantic_score"] = item["semantic_score"]
        target["semantic_norm"] = max(target["semantic_norm"], sem_norm[index])

    for index, item in enumerate(fts):
        target = merged.setdefault(item["chunk_id"], {**item, "semantic_norm": 0.0, "fts_norm": 0.0})
        target["fts_score"] = item["fts_score"]
        target["fts_norm"] = max(target["fts_norm"], fts_norm[index])

    for item in merged.values():
        item["hybrid_score"] = semantic_weight * item["semantic_norm"] + fts_weight * item["fts_norm"]
    results = sorted(merged.values(), key=lambda item: item["hybrid_score"], reverse=True)
    return results[:top_k]


def search(args: argparse.Namespace) -> list[dict]:
    load_env(args.env)
    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        raise SystemExit("VOYAGE_API_KEY missing")
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    con.execute("PRAGMA busy_timeout = 10000")
    key = model_key(args.model, "document", args.output_dimension, "float")
    if args.mode == "semantic":
        qvec = embed_query(api_key, args.api_url, args.model, args.query, args.output_dimension, args.timeout)
        semantic = semantic_results(con, qvec, key, args.semantic_pool)
        return semantic[: args.top_k]
    if args.mode == "fts":
        fts = fts_results(con, args.query, args.fts_pool)
        return fts[: args.top_k]
    qvec = embed_query(api_key, args.api_url, args.model, args.query, args.output_dimension, args.timeout)
    semantic = semantic_results(con, qvec, key, args.semantic_pool)
    fts = fts_results(con, args.query, args.fts_pool)
    return merge_results(semantic, fts, args.semantic_weight, args.fts_weight, args.top_k)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--env", type=Path, default=DEFAULT_ENV)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--model", default="voyage-4")
    parser.add_argument("--output-dimension", type=int, default=1024)
    parser.add_argument("--mode", choices=["hybrid", "semantic", "fts"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--semantic-pool", type=int, default=80)
    parser.add_argument("--fts-pool", type=int, default=80)
    parser.add_argument("--semantic-weight", type=float, default=0.65)
    parser.add_argument("--fts-weight", type=float, default=0.35)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    results = search(args)
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0
    for rank, item in enumerate(results, start=1):
        print(f"\n#{rank} hybrid={item.get('hybrid_score', 0):.4f} sem={item.get('semantic_score')} fts={item.get('fts_score')}")
        print(f"{item['source_type']} page={item['page_number']} chunk={item['chunk_index']}")
        print(item["source_path"])
        print(item["text"][:700].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

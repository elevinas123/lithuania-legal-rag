#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import hybrid_search
from evaluate_retrieval import reciprocal_rank, summarize_group


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, default=ROOT / "metadata/eval_queries_large.json")
    parser.add_argument("--out", type=Path, default=ROOT / "metadata/eval_hybrid_weight_sweep.json")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--semantic-pool", type=int, default=120)
    parser.add_argument("--fts-pool", type=int, default=120)
    parser.add_argument("--weights", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.65,0.7,0.8,0.9,1")
    args = parser.parse_args()

    cases = json.loads(args.queries.read_text(encoding="utf-8"))
    weights = [float(item) for item in args.weights.split(",")]
    by_weight = {weight: [] for weight in weights}

    base = argparse.Namespace(
        db=hybrid_search.DEFAULT_DB,
        env=hybrid_search.DEFAULT_ENV,
        api_url=hybrid_search.DEFAULT_API_URL,
        model="voyage-4",
        output_dimension=1024,
        timeout=120,
    )
    hybrid_search.load_env(base.env)
    import os
    import sqlite3

    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        raise SystemExit("VOYAGE_API_KEY missing")
    con = sqlite3.connect(f"file:{base.db}?mode=ro", uri=True)
    con.execute("PRAGMA busy_timeout = 10000")
    key = hybrid_search.model_key(base.model, "document", base.output_dimension, "float")

    for case in cases:
        qvec = hybrid_search.embed_query(api_key, base.api_url, base.model, case["query"], base.output_dimension, base.timeout)
        semantic = hybrid_search.semantic_results(con, qvec, key, args.semantic_pool)
        fts = hybrid_search.fts_results(con, case["query"], args.fts_pool)
        for sem_weight in weights:
            results = hybrid_search.merge_results(semantic, fts, sem_weight, 1 - sem_weight, args.top_k)
            rank, match_type = reciprocal_rank(results, case["chunk_id"], case["source_path"], case.get("page_number"))
            by_weight[sem_weight].append({**case, "rank": rank, "match_type": match_type})

    summary = {
        str(weight): {"semantic_weight": weight, "fts_weight": 1 - weight, **summarize_group(details)}
        for weight, details in by_weight.items()
    }
    best = max(summary.values(), key=lambda item: (item["mrr"], item["hit_at_5"], item["hit_at_1"]))
    payload = {"best": best, "summary": summary}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path

import hybrid_search


ROOT = Path(__file__).resolve().parents[1]


def reciprocal_rank(results: list[dict], expected_chunk_id: str, expected_source_path: str, expected_page_number: int | None):
    for index, result in enumerate(results, start=1):
        if result["chunk_id"] == expected_chunk_id:
            return index, "chunk"
        if result["source_path"] == expected_source_path and result.get("page_number") == expected_page_number:
            return index, "page"
        if result["source_path"] == expected_source_path:
            return index, "doc"
    return None, None


def summarize_group(details: list[dict]) -> dict:
    hits_at = {1: 0, 3: 0, 5: 0, 10: 0, 20: 0}
    rr_sum = 0.0
    for item in details:
        rank = item["rank"]
        if rank:
            rr_sum += 1 / rank
            for k in hits_at:
                if rank <= k:
                    hits_at[k] += 1
    n = len(details)
    return {
        "cases": n,
        "mrr": rr_sum / n if n else 0,
        "hit_at_1": hits_at[1] / n if n else 0,
        "hit_at_3": hits_at[3] / n if n else 0,
        "hit_at_5": hits_at[5] / n if n else 0,
        "hit_at_10": hits_at[10] / n if n else 0,
        "hit_at_20": hits_at[20] / n if n else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, default=ROOT / "metadata/eval_queries_draft.json")
    parser.add_argument("--out", type=Path, default=ROOT / "metadata/eval_results.json")
    parser.add_argument("--mode", choices=["hybrid", "semantic", "fts"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--semantic-pool", type=int, default=80)
    parser.add_argument("--fts-pool", type=int, default=80)
    parser.add_argument("--semantic-weight", type=float, default=0.65)
    parser.add_argument("--fts-weight", type=float, default=0.35)
    args = parser.parse_args()

    cases = json.loads(args.queries.read_text(encoding="utf-8"))
    details = []

    for case in cases:
        search_args = argparse.Namespace(
            query=case["query"],
            db=hybrid_search.DEFAULT_DB,
            env=hybrid_search.DEFAULT_ENV,
            api_url=hybrid_search.DEFAULT_API_URL,
            model="voyage-4",
            output_dimension=1024,
            mode=args.mode,
            top_k=args.top_k,
            semantic_pool=args.semantic_pool,
            fts_pool=args.fts_pool,
            semantic_weight=args.semantic_weight,
            fts_weight=args.fts_weight,
            timeout=120,
        )
        results = hybrid_search.search(search_args)
        rank, match_type = reciprocal_rank(
            results,
            case["chunk_id"],
            case["source_path"],
            case.get("page_number"),
        )
        details.append(
            {
                **case,
                "rank": rank,
                "match_type": match_type,
                "top_results": [
                    {
                        "chunk_id": item["chunk_id"],
                        "source_path": item["source_path"],
                        "page_number": item.get("page_number"),
                        "hybrid_score": item.get("hybrid_score"),
                        "semantic_score": item.get("semantic_score"),
                        "fts_score": item.get("fts_score"),
                        "snippet": item["text"][:350],
                    }
                    for item in results[:5]
                ],
            }
        )

    summary = {
        "mode": args.mode,
        **summarize_group(details),
    }
    by_difficulty = defaultdict(list)
    by_query_type = defaultdict(list)
    by_bucket = defaultdict(list)
    for item in details:
        by_difficulty[item.get("difficulty", "unknown")].append(item)
        by_query_type[item.get("query_type", "unknown")].append(item)
        by_bucket[item.get("bucket", "unknown")].append(item)

    breakdowns = {
        "by_difficulty": {key: summarize_group(value) for key, value in sorted(by_difficulty.items())},
        "by_query_type": {key: summarize_group(value) for key, value in sorted(by_query_type.items())},
        "by_bucket": {key: summarize_group(value) for key, value in sorted(by_bucket.items())},
    }
    payload = {"summary": summary, "breakdowns": breakdowns, "details": details}
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

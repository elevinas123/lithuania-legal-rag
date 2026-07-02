#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "metadata/eval_queries_random_walk.json")
    args = parser.parse_args()

    combined = []
    seen = set()
    for path in args.inputs:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data:
            key = (item.get("chunk_id"), item.get("query"))
            if item.get("chunk_id") and item.get("query") and key not in seen:
                combined.append(item)
                seen.add(key)

    args.out.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "cases": len(combined)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

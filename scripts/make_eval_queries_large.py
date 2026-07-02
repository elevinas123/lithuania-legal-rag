#!/usr/bin/env python3
import argparse
import json
import random
import re
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED = ROOT / "metadata/eval_seed_large.json"
DEFAULT_OUT = ROOT / "metadata/eval_queries_large.json"

STOPWORDS = {
    "apie",
    "arba",
    "buvo",
    "dalis",
    "dėl",
    "eil",
    "gali",
    "iki",
    "ir",
    "kad",
    "kaip",
    "kai",
    "kur",
    "metų",
    "nr",
    "pagal",
    "prie",
    "priedas",
    "punktas",
    "reikia",
    "savivaldybės",
    "taip",
    "teisės",
    "turi",
    "valstybės",
    "yra",
}


def strip_accents(text: str) -> str:
    replacements = str.maketrans(
        {
            "ą": "a",
            "č": "c",
            "ę": "e",
            "ė": "e",
            "į": "i",
            "š": "s",
            "ų": "u",
            "ū": "u",
            "ž": "z",
            "Ą": "A",
            "Č": "C",
            "Ę": "E",
            "Ė": "E",
            "Į": "I",
            "Š": "S",
            "Ų": "U",
            "Ū": "U",
            "Ž": "Z",
        }
    )
    return text.translate(replacements)


def words(text: str) -> list[str]:
    found = re.findall(r"[A-Za-zĄČĘĖĮŠŲŪŽąčęėįšųūž][\wĄČĘĖĮŠŲŪŽąčęėįšųūž-]{3,}", text)
    clean = []
    for word in found:
        lowered = word.lower().strip("-")
        if lowered not in STOPWORDS and not lowered.isdigit():
            clean.append(word.strip("-"))
    return clean


def keywords(text: str, source_name: str, limit: int = 5) -> list[str]:
    candidates = words(text[:900]) + words(source_name.replace("_", " ").replace("-", " "))
    scores: dict[str, int] = {}
    display: dict[str, str] = {}
    for index, word in enumerate(candidates):
        key = word.lower()
        bonus = 4 if word[:1].isupper() else 0
        bonus += 2 if len(word) >= 8 else 0
        scores[key] = scores.get(key, 0) + bonus + max(1, 10 - index // 8)
        display.setdefault(key, word)
    ranked = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [display[key] for key in ranked[:limit]] or ["dokumente"]


def make_query(seed: dict, rng: random.Random) -> tuple[str, str, str]:
    terms = keywords(seed["text_excerpt"], seed["source_name"], 6)
    topic = " ".join(terms[:3])
    extra = " ".join(terms[3:5])
    signals = seed.get("signals", {})
    bucket = seed.get("bucket", "random")

    if signals.get("has_formula_markers"):
        query_type = "formula_or_units"
        query = f"kur yra formulės arba skaičiavimai apie {topic}"
        difficulty = "hard"
    elif signals.get("has_table_markers") or bucket == "table_or_form":
        query_type = "table_lookup"
        query = f"kokioje lentelėje ar formoje rasti {topic} {extra}"
        difficulty = "medium"
    elif bucket in {"ugly_or_map", "deep_page"}:
        query_type = "obscure_appendix"
        query = f"kur priede ar plane minima {topic}"
        difficulty = "hard"
    else:
        query_type = rng.choice(["vague_topic", "document_lookup", "noisy_user"])
        if query_type == "document_lookup":
            query = f"reikia dokumento vietos apie {topic}"
            difficulty = "medium"
        elif query_type == "noisy_user":
            query = f"ka raso apie {strip_accents(topic.lower())}"
            difficulty = "hard"
        else:
            query = f"kas parašyta apie {topic}"
            difficulty = "easy"

    if rng.random() < 0.28:
        query = strip_accents(query.lower())
        query_type = f"{query_type}_no_accents"
        if difficulty == "easy":
            difficulty = "medium"

    if rng.random() < 0.12:
        query = query.replace("ie", "i", 1).replace("ai", "a", 1)
        query_type = f"{query_type}_typo"
        difficulty = "hard"

    return query.strip(), query_type, difficulty


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-file", type=Path, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-cases", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20260702)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    seeds = json.loads(args.seed_file.read_text(encoding="utf-8"))[: args.max_cases]
    cases = []
    for item in seeds:
        query, query_type, difficulty = make_query(item, rng)
        cases.append(
            {
                "chunk_id": item["chunk_id"],
                "source_path": item["source_path"],
                "page_number": item.get("page_number"),
                "query": query,
                "expected_reason": f"{item.get('bucket', 'sample')} sample from {item.get('source_name')}; query_type={query_type}",
                "difficulty": difficulty,
                "query_type": query_type,
                "bucket": item.get("bucket"),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "cases": len(cases)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

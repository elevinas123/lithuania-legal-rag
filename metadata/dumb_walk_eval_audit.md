# Dumb Walk Retrieval Eval Audit

## Purpose

This benchmark repeats the random-walk method, but asks agents to write weaker, less direct queries: vague layperson wording, no accents, typos, wrong-but-related vocabulary, partial memory, and practical questions.

## Source Assignment Files

- `metadata/dumb_walk_assignment_plato.json`: 60 snippets
- `metadata/dumb_walk_assignment_hume.json`: 60 snippets
- `metadata/dumb_walk_assignment_weil.json`: 60 snippets
- `metadata/dumb_walk_assignment_seneca.json`: 60 snippets

## Agent Output Query Files

- `metadata/eval_queries_dumb_walk_plato.json`: 25 queries
- `metadata/eval_queries_dumb_walk_hume.json`: 25 queries
- `metadata/eval_queries_dumb_walk_weil.json`: 25 queries
- `metadata/eval_queries_dumb_walk_seneca.json`: 25 queries
- `metadata/eval_queries_dumb_walk.json`: merged 100-query file

## Worker Prompt Template

This prompt was sent with `{name}` replaced by `plato`, `hume`, `weil`, or `seneca`.

```text
Workspace: /Users/elvinas/Documents/Codex/2026-07-02/hey/lithuania-legal-rag. You are creating a deliberately harder/dumber human random-walk retrieval eval. You are not alone in the codebase; do not revert or edit anyone else's work. Ownership: create only metadata/eval_queries_dumb_walk_{name}.json.

Read metadata/dumb_walk_assignment_{name}.json. Wander through those snippets and optionally inspect full chunks in data/legal_chunks.sqlite read-only. Pick about 25 items that seem useful/interesting/obscure.

For each selected item, write a Lithuanian search query like a confused layperson who does NOT know the official terms. Make queries less direct than the previous random-walk set. Rules:
- Prefer short/vague queries, 4-12 words.
- Often omit exact document titles, official form numbers, exact table names, exact article names, and exact municipality if the query can still be plausible.
- Use everyday wording, incomplete memory, no accents sometimes, typo-ish spelling sometimes.
- Include some wrong-but-related wording, e.g. 'leidimas' vs 'prašymas', 'bauda' vs 'atsakomybė', 'vanduo vamzdziai' vs official infrastructure terms.
- Avoid just copying rare proper nouns from the snippet.
- Still make the query connected enough that retrieval has a fair chance.

Output JSON array at metadata/eval_queries_dumb_walk_{name}.json with fields: chunk_id, source_path, page_number, query, expected_reason, difficulty, query_type. Use query_type values like vague_layperson, wrong_terms, no_accents, typo, half_memory, practical_question. Do not edit scripts or .env. Final answer with file path and count only.
```

## Retrieval Result Files

- `metadata/eval_results_dumb_walk_hybrid.json`
- `metadata/eval_results_dumb_walk_semantic.json`
- `metadata/eval_results_dumb_walk_fts.json`
- `metadata/eval_comparison_dumb_walk_summary.json`

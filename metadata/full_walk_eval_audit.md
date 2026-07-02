# Full Walk Retrieval Eval Audit

## Purpose

This benchmark runs larger random walks against the expanded corpus:

- `1,960` text-usable docs
- `33,735` chunks
- Voyage `voyage-4` embeddings for every chunk

Agents inspect random snippets and create mixed query styles: confused layperson, normal practical questions, table/form/formula lookups, and some cross-language/mixed-language queries.

## Assignment Files

- `metadata/full_walk_assignment_aristotle.json`
- `metadata/full_walk_assignment_simone.json`
- `metadata/full_walk_assignment_noether.json`
- `metadata/full_walk_assignment_turing.json`
- `metadata/full_walk_assignment_curie.json`
- `metadata/full_walk_assignment_kant.json`

Only five workers were launched initially due to the active agent limit.

## Worker Prompt Template

```text
Workspace: /Users/elvinas/Documents/Codex/2026-07-02/hey/lithuania-legal-rag. You are creating a full-scale random-walk retrieval eval on the expanded corpus. You are not alone in the codebase; do not revert or edit anyone else's work. Ownership: create only metadata/eval_queries_full_walk_{name}.json.

Read metadata/full_walk_assignment_{name}.json. Wander through the 100 snippets; optionally inspect full chunks in data/legal_chunks.sqlite read-only. Pick about 40 items that are interesting, obscure, table-ish, legally useful, weird, or realistic for RAG testing.

For each selected item, write a Lithuanian search query a user might ask after vaguely remembering or needing that info. Mix styles:
- 35% confused/layperson/dumb queries: short, no exact official terms, no accents or typos sometimes, wrong-but-related terms.
- 35% normal practical Lithuanian questions.
- 20% document/table/form/formula lookups.
- 10% cross-language or mixed-language if plausible, e.g. Polish/English term plus Lithuanian.
Avoid copying long rare phrases verbatim, but keep query connected enough to be fair.

Output JSON array at metadata/eval_queries_full_walk_{name}.json with fields: chunk_id, source_path, page_number, query, expected_reason, difficulty, query_type. Use difficulty easy/medium/hard/very_hard. Do not edit scripts or .env. Final answer with file path and count only.
```

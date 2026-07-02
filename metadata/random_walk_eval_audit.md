# Random Walk Retrieval Eval Audit

## Source Assignment Files

Each assignment file contains random chunk candidates shown to an agent. Fields include `chunk_id`, `source_path`, `source_type`, `page_number`, `chunk_index`, `chars`, and `snippet`.

- `metadata/random_walk_assignment_rawls.json`: 60 snippets
- `metadata/random_walk_assignment_socrates.json`: 60 snippets
- `metadata/random_walk_assignment_arendt.json`: 60 snippets

The fourth agent, `nietzsche`, was redirected from an earlier task and used the project DB/random snippets directly.

## Agent Output Query Files

Each output file contains the actual user-style search queries produced by an agent. Fields include `chunk_id`, `source_path`, `page_number`, `query`, `expected_reason`, `difficulty`, and `query_type`.

- `metadata/eval_queries_random_walk_rawls.json`: 25 queries
- `metadata/eval_queries_random_walk_socrates.json`: 25 queries
- `metadata/eval_queries_random_walk_arendt.json`: 25 queries
- `metadata/eval_queries_random_walk_nietzsche.json`: 25 queries
- `metadata/eval_queries_random_walk.json`: merged 100-query file

## Worker Prompt Template

This prompt was sent to the three new random-walk workers, with `{name}` replaced by `rawls`, `socrates`, or `arendt`:

```text
Workspace: /Users/elvinas/Documents/Codex/2026-07-02/hey/lithuania-legal-rag. You are doing a human-style random-walk retrieval evaluation. You are not alone in the codebase; do not revert or edit anyone else's work. Ownership: create only metadata/eval_queries_random_walk_{name}.json.

Read metadata/random_walk_assignment_{name}.json. Randomly/wanderingly inspect those snippets and, if useful, look up full chunks in data/legal_chunks.sqlite read-only. Pick about 25 items that are interesting, obscure, table-ish, legally useful, weird, or something a person might remember vaguely. For each selected item, write a human-style Lithuanian search query that is NOT just a copy of the text. Mix styles: vague question, no accents, typos, municipality-specific, table/form lookup, formula/rule lookup. Keep expected chunk_id/source_path/page_number from the assignment.

Output JSON array at metadata/eval_queries_random_walk_{name}.json with fields: chunk_id, source_path, page_number, query, expected_reason, difficulty, query_type. Do not edit scripts or .env. Final answer with file path and count only.
```

## Redirect Prompt For Nietzsche

```text
Pause the automatic large query generation task. New direction: do a human-style random walk instead. In /Users/elvinas/Documents/Codex/2026-07-02/hey/lithuania-legal-rag, randomly inspect chunks/PDF/DOCX text from the SQLite DB or extracted files, pick about 25 things you personally find interesting/obscure/useful, then write search queries a human might ask after vaguely remembering them. Output metadata/eval_queries_random_walk_nietzsche.json with schema: chunk_id, source_path, page_number, query, expected_reason, difficulty, query_type. Do not edit scripts. Do not use metadata/eval_queries_large.json as your source. Final answer with file and count only.
```

## Retrieval Result Files

- `metadata/eval_results_random_walk_hybrid.json`
- `metadata/eval_results_random_walk_semantic.json`
- `metadata/eval_results_random_walk_fts.json`
- `metadata/eval_comparison_random_walk_summary.json`

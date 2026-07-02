# Runbook

This repo has two realistic modes.

## Mode A: Demo From The Prebuilt DB

Use this when you want the fastest handoff. The friend does not need the PDFs/DOCX or extraction pipeline.

1. Clone the repo.
2. Install Python dependencies.
3. Put a Voyage API key in `.env`.
4. Unpack the DB artifact so `data/legal_chunks.sqlite` exists.
5. Run search.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# set VOYAGE_API_KEY in .env

python scripts/hybrid_search.py "sveikatos draudimo sutarties nutraukimas" --top-k 5
python scripts/hybrid_search.py "šilumos keitimo formulės" --top-k 5
python scripts/hybrid_search.py "kokios taisyklės yra naftai pervežti" --top-k 5
```

Search modes:

```bash
python scripts/hybrid_search.py "query" --mode hybrid --top-k 10
python scripts/hybrid_search.py "query" --mode semantic --top-k 10
python scripts/hybrid_search.py "query" --mode fts --top-k 10
```

Hybrid search embeds the query with Voyage, does a full scan over stored chunk vectors, gets FTS results from SQLite, then merges the two result lists. This is fine for a 33k chunk proof of concept. For millions of chunks, move vectors to a vector index or Azure AI Search.

## Mode B: Rebuild The Corpus

Use this when you want to verify the full pipeline or change chunking/extraction.

```bash
python scripts/download_tar_attachments_paged.py \
  --target 10GiB \
  --extensions pdf,docx \
  --workers 8

python scripts/extract_documents.py \
  --input data/raw/tar-priedai \
  --output data/extracted-fast \
  --workers 8 \
  --ocr off \
  --pdf-engine pypdf \
  --tables off

python scripts/chunk_extracted.py \
  --input data/extracted-fast \
  --output data/chunks/chunks.jsonl \
  --max-chars 3500 \
  --overlap 350 \
  --min-chars 200

python scripts/import_chunks_to_sqlite.py \
  --chunks data/chunks/chunks.jsonl \
  --db data/legal_chunks.sqlite

python scripts/embed_chunks_voyage.py \
  --db data/legal_chunks.sqlite \
  --batch-size 128 \
  --max-batch-tokens 300000
```

OCR is intentionally off in the default flow. The current proof of concept focuses on text-bearing PDFs and DOCX files. Scanned/table-heavy documents should be handled as a separate quality-improvement pass.

## Useful Checks

```bash
sqlite3 data/legal_chunks.sqlite "
SELECT COUNT(*) AS documents FROM documents;
SELECT COUNT(*) AS chunks FROM chunks;
SELECT model, COUNT(*) FROM chunk_embeddings GROUP BY model;
"

python scripts/hybrid_search.py "prašymas nutraukti gyvybės draudimo sutartį" --top-k 5 --json
```

## Run Evaluation

```bash
python scripts/evaluate_retrieval.py \
  --queries metadata/eval_queries_full_walk.json \
  --out metadata/eval_results_full_walk_hybrid_top20.json \
  --mode hybrid \
  --top-k 20 \
  --semantic-pool 200 \
  --fts-pool 200
```

The checked-in summary is in `metadata/eval_comparison_full_walk_top20_summary.json`.

# Lithuania Legal RAG

Proof-of-concept RAG corpus for Lithuanian legal/government attachments from the public TAR dataset.

The useful handoff is:

- Git repo: code, docs, small evaluation summaries.
- Separate DB artifact: `data/legal_chunks.sqlite` with extracted chunks, FTS index, and Voyage embeddings.
- Optional raw corpus artifact: `data/raw/tar-priedai/` if someone wants to re-run extraction from PDFs/DOCX.

Do not commit `.env`, raw PDFs/DOCX, extracted text, chunk JSONL/CSV, or SQLite files.

## Current Corpus

- Raw files: about 5.2 GB, 2,600 PDF/DOCX files.
- Text-usable documents: 1,960.
- Chunks: 33,735.
- Embeddings: 33,735 Voyage `voyage-4` vectors, 1024 dimensions.
- SQLite DB: about 501 MB.

## Quick Start With Prebuilt DB

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and add VOYAGE_API_KEY

# unpack/copy the shared DB so this file exists:
# data/legal_chunks.sqlite

python scripts/hybrid_search.py "kokios taisykles yra naftai pervezti" --top-k 5
```

The query is embedded with Voyage at search time. The documents are already embedded inside SQLite.

## Rebuild From Raw Files

```bash
python scripts/extract_documents.py \
  --input data/raw/tar-priedai \
  --output data/extracted-fast \
  --workers 8 \
  --ocr off \
  --pdf-engine pypdf \
  --tables off

python scripts/chunk_extracted.py \
  --input data/extracted-fast \
  --output data/chunks/chunks.jsonl

python scripts/import_chunks_to_sqlite.py \
  --chunks data/chunks/chunks.jsonl \
  --db data/legal_chunks.sqlite

python scripts/embed_chunks_voyage.py \
  --db data/legal_chunks.sqlite \
  --batch-size 128 \
  --max-batch-tokens 300000
```

## Download More TAR Attachments

```bash
python scripts/download_tar_attachments_paged.py \
  --target 10GiB \
  --extensions pdf,docx \
  --workers 8
```

If the public endpoint has transient timeouts, re-run with `--retry-failed`.

## Evaluation Snapshot

The largest random-walk evaluation used 160 generated queries against 33,735 chunks:

- Hybrid search Hit@20: 85.6%.
- Semantic-only Hit@20: 85.6%.
- FTS-only Hit@20: 68.1%.

Many exact-source misses were near-duplicate legal/municipal documents with the same text patterns, so answer-useful retrieval is likely better than strict exact-document retrieval.

See [docs/RUNBOOK.md](docs/RUNBOOK.md), [docs/ARTIFACTS.md](docs/ARTIFACTS.md), and [docs/EVALUATION.md](docs/EVALUATION.md).

# Artifacts

Git should contain the code and docs. Data should be shared separately.

## Recommended Handoff

Share these:

- Git repo URL.
- `legal-rag-db.tar.gz` or equivalent archive containing `data/legal_chunks.sqlite`.
- Optional raw corpus archive or cloud folder containing `data/raw/tar-priedai/`.

Do not share:

- `.env` with a real API key.
- SQLite `-wal` / `-shm` sidecars as the primary artifact.
- Intermediate extracted/chunk files unless debugging extraction.

## Why The DB Is Enough For Demo

The SQLite DB contains:

- `documents`: one row per extracted source document.
- `chunks`: chunk text, source path, source type, page number, chunk index.
- `chunks_fts`: SQLite FTS5 index over chunk text.
- `chunk_embeddings`: Voyage vectors for each chunk.
- `embedding_runs`: embedding run metadata.

For retrieval demos, the raw PDFs/DOCX are not needed. They are useful only if the friend wants to inspect originals or rebuild extraction.

## Prepare A Shareable DB Archive

```bash
python scripts/prepare_db_artifact.py --out legal-rag-db.tar.gz
```

This checkpoints SQLite, removes empty WAL/SHM sidecars if possible, and writes a compressed archive with the DB plus small metadata files.

## Artifact Sizes

Current local sizes:

- `data/raw/tar-priedai/`: about 5.2 GB.
- `data/extracted-fast/`: about 191 MB.
- `data/chunks/`: about 180 MB.
- `data/legal_chunks.sqlite`: about 501 MB.

Best practical sharing setup:

- Put code on GitHub/GitLab.
- Put `legal-rag-db.tar.gz` in Google Drive, S3, Azure Blob, or a GitHub Release if size limits allow.
- Keep raw PDFs/DOCX in cloud storage only if needed.

#!/usr/bin/env python3
import argparse
import sqlite3
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data/legal_chunks.sqlite"
DEFAULT_OUT = ROOT / "legal-rag-db.tar.gz"
DEFAULT_EXTRA = [
    ROOT / "metadata/chunk_summary.json",
    ROOT / "metadata/eval_comparison_full_walk_top20_summary.json",
    ROOT / "docs/ARTIFACTS.md",
    ROOT / "docs/RUNBOOK.md",
]


def checkpoint(db_path: Path) -> None:
    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.commit()
    finally:
        con.close()


def cleanup_sidecars(db_path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        path = Path(str(db_path) + suffix)
        if path.exists() and path.stat().st_size == 0:
            path.unlink()


def add_if_exists(archive: tarfile.TarFile, path: Path) -> None:
    if path.exists():
        archive.add(path, arcname=str(path.relative_to(ROOT)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if not args.db.exists():
        raise SystemExit(f"DB not found: {args.db}")

    checkpoint(args.db)
    cleanup_sidecars(args.db)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.out, "w:gz") as archive:
        archive.add(args.db, arcname=str(args.db.relative_to(ROOT)))
        for path in DEFAULT_EXTRA:
            add_if_exists(archive, path)

    print(f"Wrote {args.out} ({args.out.stat().st_size / (1024**2):.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

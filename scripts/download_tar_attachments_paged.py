#!/usr/bin/env python3
import argparse
import concurrent.futures
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_tar_attachments import (  # noqa: E402
    API_URL,
    FIELDS,
    download,
    existing_manifest,
    open_url,
    parse_size,
    write_row,
)


def fetch_rows(limit: int, offset: int) -> list[dict]:
    query = f"select({','.join(FIELDS)})&limit({limit})&offset({offset})"
    with open_url(f"{API_URL}?{query}") as response:
        payload = json.loads(response.read().decode("utf-8"))
    if "errors" in payload:
        raise RuntimeError(payload["errors"])
    return payload.get("_data", [])


def manifest_total(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8") as handle:
        return sum(
            int(row.get("size_bytes") or 0)
            for row in csv.DictReader(handle)
            if row.get("status") == "ok"
        )


def failed_urls(path: Path, retry_failed: bool) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        failed = set()
        for row in csv.DictReader(handle):
            if row.get("status") != "error":
                continue
            error = (row.get("error") or "").lower()
            retryable = (
                "timeout" in error
                or "timed out" in error
                or "httperror 5" in error
                or "httperror 524" in error
            )
            if retry_failed and retryable:
                continue
            failed.add(row["priedo_url"])
        return failed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/raw/tar-priedai"))
    parser.add_argument("--metadata-dir", type=Path, default=Path("metadata/tar_priedai_batches"))
    parser.add_argument("--manifest", type=Path, default=Path("metadata/download_manifest.csv"))
    parser.add_argument("--target", type=parse_size, default=parse_size("10GiB"))
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--start-offset", type=int, default=0)
    parser.add_argument("--max-offset", type=int, default=121091)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--extensions", default="pdf")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry previous timeout/5xx failures. Without this, all failed URLs are skipped.",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    args.metadata_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    allowed = {item.strip().lower() for item in args.extensions.split(",") if item.strip()}
    completed = existing_manifest(args.manifest)
    failed = failed_urls(args.manifest, args.retry_failed)
    total = manifest_total(args.manifest)

    print(f"Target: {args.target / (1024**3):.2f} GiB", flush=True)
    print(f"Manifest total: {total / (1024**3):.2f} GiB; completed={len(completed)} failed={len(failed)}", flush=True)

    for offset in range(args.start_offset, args.max_offset, args.batch_size):
        if total >= args.target:
            break

        print(f"Fetching batch offset={offset} limit={args.batch_size}", flush=True)
        rows = fetch_rows(args.batch_size, offset)
        if not rows:
            break

        (args.metadata_dir / f"offset_{offset:06d}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        candidates = [
            row
            for row in rows
            if row.get("priedo_url")
            and row["priedo_url"] not in completed
            and row["priedo_url"] not in failed
            and (row.get("failo_pletinys") or "").lower().strip() in allowed
        ]
        candidates.sort(key=lambda row: -len(row.get("priedo_tekstas") or ""))
        print(f"Batch rows={len(rows)} candidates={len(candidates)}", flush=True)

        started = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(download, row, args.out): (index, row)
                for index, row in enumerate(candidates, start=1)
            }
            for future in concurrent.futures.as_completed(futures):
                index, row = futures[future]
                result = future.result()
                if result.get("status") == "ok":
                    total += int(result.get("size_bytes") or 0)
                result.update(
                    {
                        "priedo_id": row.get("priedo_id", ""),
                        "dokumento_id": row.get("dokumento_id", ""),
                        "priedo_pav": row.get("priedo_pav", ""),
                        "failo_pletinys": row.get("failo_pletinys", ""),
                        "priedo_url": row.get("priedo_url", ""),
                        "extracted_text_chars": len(row.get("priedo_tekstas") or ""),
                    }
                )
                write_row(args.manifest, result)

                if result["status"] == "ok":
                    completed.add(row["priedo_url"])
                    print(
                        f"[offset={offset} {index}/{len(candidates)}] "
                        f"{total / (1024**3):6.2f} GiB "
                        f"{result['size_bytes'] / (1024**2):7.1f} MiB "
                        f"{row.get('failo_pletinys')} {row.get('priedo_pav')}",
                        flush=True,
                    )
                else:
                    failed.add(row["priedo_url"])
                    print(f"[offset={offset} {index}/{len(candidates)}] ERROR {result['error']}", flush=True)

                if total >= args.target:
                    executor.shutdown(wait=False, cancel_futures=True)
                    break

        elapsed = max(time.time() - started, 0.001)
        print(
            f"Finished offset={offset}; total={total / (1024**3):.2f} GiB; "
            f"batch_time={elapsed:.1f}s",
            flush=True,
        )

    print(f"Final manifest total: {total / (1024**3):.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

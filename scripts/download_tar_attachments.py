#!/usr/bin/env python3
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


API_URL = (
    "https://get.data.gov.lt/datasets/gov/lrsk/teises_aktai/"
    "Priedas/:format/json"
)

FIELDS = [
    "priedo_id",
    "dokumento_id",
    "priedo_pav",
    "failo_pletinys",
    "priedo_url",
    "priedo_tekstas",
]


def parse_size(value: str) -> int:
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmgt]?i?b?)?\s*", value.lower())
    if not match:
        raise argparse.ArgumentTypeError(f"invalid size: {value!r}")
    amount = float(match.group(1))
    unit = match.group(2) or "b"
    scale = {
        "b": 1,
        "k": 1000,
        "kb": 1000,
        "m": 1000**2,
        "mb": 1000**2,
        "g": 1000**3,
        "gb": 1000**3,
        "t": 1000**4,
        "tb": 1000**4,
        "ki": 1024,
        "kib": 1024,
        "mi": 1024**2,
        "mib": 1024**2,
        "gi": 1024**3,
        "gib": 1024**3,
        "ti": 1024**4,
        "tib": 1024**4,
    }[unit]
    return int(amount * scale)


def safe_name(value: str, fallback: str) -> str:
    value = (value or "").strip() or fallback
    value = re.sub(r"[^\w .()\\[\\]-]+", "_", value, flags=re.UNICODE)
    value = re.sub(r"\s+", " ", value).strip(" .")
    return value[:120] or fallback


def open_url(url: str, timeout: int = 180):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "lithuania-legal-rag-corpus/0.1",
            "Accept": "*/*",
        },
    )
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_rows(limit: int) -> list[dict]:
    query = f"select({','.join(FIELDS)})&limit({limit})"
    with open_url(f"{API_URL}?{query}") as response:
        payload = json.loads(response.read().decode("utf-8"))
    if "errors" in payload:
        raise RuntimeError(payload["errors"])
    return payload.get("_data", [])


def existing_manifest(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["priedo_url"] for row in csv.DictReader(handle) if row.get("status") == "ok"}


def write_row(path: Path, row: dict):
    exists = path.exists()
    fields = [
        "status",
        "path",
        "size_bytes",
        "sha256",
        "content_type",
        "priedo_id",
        "dokumento_id",
        "priedo_pav",
        "failo_pletinys",
        "priedo_url",
        "extracted_text_chars",
        "error",
    ]
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def is_retryable_error(exc: Exception) -> bool:
    text = repr(exc).lower()
    if isinstance(exc, urllib.error.HTTPError) and 500 <= exc.code <= 599:
        return True
    return (
        "timed out" in text
        or "timeout" in text
        or "httperror 5" in text
        or "httperror 524" in text
        or "temporarily unavailable" in text
        or "connection reset" in text
        or "remote end closed" in text
    )


def download(row: dict, out_dir: Path, retries: int = 3, backoff: float = 2.0) -> dict:
    ext = (row.get("failo_pletinys") or "").lower().strip() or "bin"
    priedo_id = row.get("priedo_id") or hashlib.sha1(row["priedo_url"].encode()).hexdigest()[:16]
    label = safe_name(row.get("priedo_pav") or "", priedo_id)
    if not label.lower().endswith(f".{ext}"):
        label = f"{label}.{ext}"
    filename = f"{priedo_id}_{label}"
    target = out_dir / ext / filename
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and target.stat().st_size > 0:
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        return {
            "status": "ok",
            "path": str(target),
            "size_bytes": target.stat().st_size,
            "sha256": digest,
            "content_type": "",
            "error": "",
        }

    tmp = target.with_suffix(target.suffix + ".part")
    digest = hashlib.sha256()
    size = 0
    last_error = None
    for attempt in range(1, retries + 1):
        digest = hashlib.sha256()
        size = 0
        try:
            with open_url(row["priedo_url"]) as response, tmp.open("wb") as handle:
                content_type = response.headers.get("content-type", "")
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            tmp.replace(target)
            return {
                "status": "ok",
                "path": str(target),
                "size_bytes": size,
                "sha256": digest.hexdigest(),
                "content_type": content_type,
                "error": "",
            }
        except Exception as exc:
            last_error = exc
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
            if attempt < retries and is_retryable_error(exc):
                time.sleep(backoff * attempt)
                continue
            break

    return {
        "status": "error",
        "path": str(target),
        "size_bytes": 0,
        "sha256": "",
        "content_type": "",
        "error": repr(last_error),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/raw/tar-priedai"))
    parser.add_argument("--metadata", type=Path, default=Path("metadata/tar_priedai_rows.json"))
    parser.add_argument("--manifest", type=Path, default=Path("metadata/download_manifest.csv"))
    parser.add_argument("--target", type=parse_size, default=parse_size("10GiB"))
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--extensions",
        default="pdf,docx,xlsx,doc,odt,ods,jpg,jpeg,png",
        help="comma-separated extensions to download, in priority order",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    print(f"Fetching TAR attachment metadata, limit={args.limit}...", flush=True)
    rows = fetch_rows(args.limit)
    args.metadata.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    allowed = [item.strip().lower() for item in args.extensions.split(",") if item.strip()]
    allowed_index = {ext: index for index, ext in enumerate(allowed)}
    candidates = [
        row
        for row in rows
        if row.get("priedo_url") and (row.get("failo_pletinys") or "").lower().strip() in allowed_index
    ]
    candidates.sort(
        key=lambda row: (
            allowed_index[(row.get("failo_pletinys") or "").lower().strip()],
            -(len(row.get("priedo_tekstas") or "")),
        )
    )

    completed = existing_manifest(args.manifest)
    total = sum(
        int(row.get("size_bytes") or 0)
        for row in csv.DictReader(args.manifest.open(encoding="utf-8"))
        if row.get("status") == "ok"
    ) if args.manifest.exists() else 0

    print(f"Rows: {len(rows)}; candidates: {len(candidates)}; already downloaded: {len(completed)}", flush=True)
    print(f"Target: {args.target / (1024**3):.2f} GiB; current manifest total: {total / (1024**3):.2f} GiB", flush=True)

    started = time.time()
    pending = [
        (index, row)
        for index, row in enumerate(candidates, start=1)
        if row["priedo_url"] not in completed
    ]

    def handle_result(index: int, row: dict, result: dict):
        nonlocal total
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
            print(
                f"[{index}/{len(candidates)}] {total / (1024**3):6.2f} GiB "
                f"{result['size_bytes'] / (1024**2):7.1f} MiB "
                f"{row.get('failo_pletinys')} {row.get('priedo_pav')}",
                flush=True,
            )
        else:
            print(f"[{index}/{len(candidates)}] ERROR {row.get('priedo_url')} {result['error']}", flush=True)

    if args.workers <= 1:
        for index, row in pending:
            if total >= args.target:
                break
            handle_result(index, row, download(row, args.out))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(download, row, args.out): (index, row)
                for index, row in pending
            }
            for future in concurrent.futures.as_completed(futures):
                index, row = futures[future]
                handle_result(index, row, future.result())
                if total >= args.target:
                    executor.shutdown(wait=False, cancel_futures=True)
                    break

    elapsed = max(time.time() - started, 0.001)
    print(f"Downloaded manifest total: {total / (1024**3):.2f} GiB in {elapsed:.1f}s", flush=True)
    if total < args.target:
        print("Target not reached from this metadata slice; add more sources or raise API coverage.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

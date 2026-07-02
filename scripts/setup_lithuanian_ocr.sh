#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TESSDATA_DIR="$ROOT_DIR/vendor/tessdata"
mkdir -p "$TESSDATA_DIR"

download_lang() {
  local lang="$1"
  local url="https://github.com/tesseract-ocr/tessdata_fast/raw/main/${lang}.traineddata"
  local target="$TESSDATA_DIR/${lang}.traineddata"

  if [[ -s "$target" ]]; then
    echo "OCR data already exists: $target"
    return
  fi

  echo "Downloading $lang Tesseract data to $target"
  curl -L --fail --retry 3 --output "$target" "$url"
}

download_lang lit
download_lang eng

echo "Done. Use OCR language: lit+eng"

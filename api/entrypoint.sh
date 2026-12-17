#!/usr/bin/env bash
set -e

mkdir -p /app/data/processed /app/data/raw

if [ ! -f "/app/data/processed/products_metadata.db" ]; then
  echo "[entrypoint] products_metadata.db not found. Building from CDN..."
  python src/enrich_metadata.py --build
fi

if [ ! -f "/app/data/processed/dataset.npz" ]; then
  if [ -n "${DATASET_NPZ_URL:-}" ]; then
    echo "[entrypoint] Downloading dataset.npz from DATASET_NPZ_URL..."
    python -c "import os, urllib.request; urllib.request.urlretrieve(os.environ['DATASET_NPZ_URL'], '/app/data/processed/dataset.npz')"
  else
    echo "[entrypoint] ERROR: data/processed/dataset.npz is missing and DATASET_NPZ_URL is not set."
    exit 1
  fi
fi

exec uvicorn api.app:app --host 0.0.0.0 --port "${PORT:-8000}"

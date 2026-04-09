#!/usr/bin/env bash
set -euo pipefail

COMPETITION="hull-tactical-market-prediction"
TARGET_DIR="data/raw"

mkdir -p "$TARGET_DIR"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "[INFO] kaggle CLI not found. Installing..."
  python -m pip install --upgrade kaggle
fi

if [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ -z "${KAGGLE_USERNAME:-}" -o -z "${KAGGLE_KEY:-}" ]; then
  echo "[ERROR] Kaggle credentials not found."
  echo "Place kaggle.json at ~/.kaggle/kaggle.json or set KAGGLE_USERNAME and KAGGLE_KEY."
  exit 1
fi

chmod 600 "$HOME/.kaggle/kaggle.json" 2>/dev/null || true

echo "[INFO] Downloading competition files for $COMPETITION ..."
kaggle competitions download -c "$COMPETITION" -p "$TARGET_DIR"

echo "[INFO] Unzipping archives in $TARGET_DIR ..."
find "$TARGET_DIR" -maxdepth 1 -name '*.zip' -print -exec unzip -o {} -d "$TARGET_DIR" \;

echo "[DONE] Files are in $TARGET_DIR"

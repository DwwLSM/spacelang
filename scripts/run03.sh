#!/usr/bin/env bash
# One-click SpaceLang Run 03 launcher (University T4 Linux server or local GPU machine).
# Usage: bash scripts/run03.sh --work-dir runs/run03 --monitor
#        bash scripts/run03.sh --resume --monitor --custom-qa-dir /path/to/custom_qa
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: $PYTHON_BIN not found. Set PYTHON=/path/to/python3 (>=3.10)." >&2
  exit 2
fi

exec "$PYTHON_BIN" training/run03_deploy.py --bootstrap "$@"

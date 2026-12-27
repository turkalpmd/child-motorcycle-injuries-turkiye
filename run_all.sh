#!/usr/bin/env bash
# Run every script in order. Usage: ./run_all.sh [first script number]
set -euo pipefail
cd "$(dirname "$0")"
first=${1:-01}
for f in scripts/[0-9][0-9]_*.py; do
  n=$(basename "$f" | cut -c1-2)
  if [[ "$n" < "$first" ]]; then continue; fi
  echo "== $f"
  "${PYTHON:-python3}" "$f"
done

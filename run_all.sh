#!/usr/bin/env bash
# Regenerate every result, plot-data file and figure, then check every number of the article.
#   ./run_all.sh /path/to/supplementary_min   all stages (needs the supplementary archive)
#   ./run_all.sh                              stages 2 and 3 only (no supplement needed)
# Set PYTHON to choose the interpreter (default: python3).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
if [ $# -ge 1 ]; then
  "$PY" analysis/scripts/run_all.py --supp "$1"
else
  "$PY" analysis/scripts/run_all.py --stage2
fi
"$PY" analysis/scripts/verify_article_numbers.py analysis/results

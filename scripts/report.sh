#!/usr/bin/env bash

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
if [[ $# -eq 0 ]]; then
  set -- \
    --results-dir "$PROJECT_ROOT/results/small" \
    --ragchecker-dir "$PROJECT_ROOT/results/small/ragchecker" \
    --output-dir "$PROJECT_ROOT/reports/small"
fi
run_python -m rag_benchmark.reporting.report "$@"

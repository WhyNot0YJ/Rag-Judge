#!/usr/bin/env bash

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
if [[ $# -eq 0 ]]; then
  set -- --results-dir "$PROJECT_ROOT/results/small" --output-dir "$PROJECT_ROOT/results/small/ragchecker"
fi
run_python -m rag_benchmark.evaluation.cli "$@"

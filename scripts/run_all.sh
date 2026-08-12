#!/usr/bin/env bash

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

if [[ $# -eq 0 ]]; then
  set -- --stage smoke
fi
run_python -m rag_benchmark.run_all "$@"

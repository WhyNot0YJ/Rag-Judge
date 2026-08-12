#!/usr/bin/env bash

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
run_python -m rag_benchmark.run_all --stage smoke "$@"

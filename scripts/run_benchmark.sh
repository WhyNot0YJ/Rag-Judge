#!/usr/bin/env bash

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
run_python -m benchmark "$@"

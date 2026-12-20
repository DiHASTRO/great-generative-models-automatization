#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
.venv/bin/python -m scripts.record_demo

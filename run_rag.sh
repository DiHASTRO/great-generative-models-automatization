#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    python3.12 -m venv .venv
fi
python=.venv/bin/python
if ! "$python" -c 'import openai, dotenv, pydantic, numpy; assert pydantic.VERSION.startswith("2.")' 2>/dev/null; then
    "$python" -m pip install 'openai>=1.50' 'pydantic>=2.7,<3' python-dotenv 'numpy>=1.26'
fi
"$python" -m src.evaluate_rag

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv run --locked python -m unittest discover -s tests -v
node --test tests/test_browser_roi.mjs

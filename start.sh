#!/usr/bin/env bash
# Start the server, installing and building whatever is missing or out of date.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

uv sync --no-dev --inexact --quiet

built=frontend/build/index.html
if [[ ! -f "$built" ]] || [[ -n "$(find frontend/src frontend/index.html frontend/package-lock.json -newer "$built" -print -quit)" ]]; then
    [[ -d frontend/node_modules ]] || npm ci --prefix frontend
    npm run build --prefix frontend
fi

echo "http://${HOST:-localhost}:${PORT:-7860}"
exec .venv/bin/python -m app.main

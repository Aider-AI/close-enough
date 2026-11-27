#!/usr/bin/env bash
# Run the typing log's server (kb/server.py) on this machine, on localhost only. `tailscale serve 8000` lets the
# phone reach it.
cd "$(dirname "$0")/.." && exec uv run uvicorn kb.server:app --host 127.0.0.1 --port "${PORT:-8000}" "$@"

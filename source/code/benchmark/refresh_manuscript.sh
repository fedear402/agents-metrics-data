#!/usr/bin/env bash
# Rebuild the two-model data, figures, and tables from saved responses (pass --no-render).
# Arguments pass directly to code/paper/rebuild.py. No provider calls occur.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec uv run --no-sync python code/paper/rebuild.py "$@"

#!/usr/bin/env bash
# One command: sets itself up on first run, then makes the next videos.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -f .venv/.ready ] || [ requirements.txt -nt .venv/.ready ]; then
  echo "First-time setup..."
  "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Python 3.10 or newer is needed."; exit 1; }
  [ -d .venv ] || "$PY" -m venv .venv
  .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt
  touch .venv/.ready
fi
if [ "${1:-}" = "build-assets" ]; then          # only needed if you change the 3D character or sets
  .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements-3d.txt
  for t in close mid side; do .venv/bin/python blender/render_character.py "$t"; done
  exec .venv/bin/python blender/render_scenes.py all
fi
exec .venv/bin/python -m studio "$@"

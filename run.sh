#!/usr/bin/env bash
# One command: sets itself up on first run, then makes the next videos.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -f .venv/.ready ] || [ requirements.txt -nt .venv/.ready ]; then
  echo "First-time setup..."
  "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Python 3.10 or newer is needed."; exit 1; }
  [ -d .venv ] || "$PY" -m venv .venv
  if [ "$(uname -s)" = Linux ] && ! command -v nvidia-smi >/dev/null; then    # CPU build of PyTorch: gigabytes smaller
    .venv/bin/python -m pip install -q --disable-pip-version-check torch torchaudio --index-url https://download.pytorch.org/whl/cpu 2>/dev/null || true
  fi
  .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt
  touch .venv/.ready
fi
if [ "${1:-}" = "setup-3d" ] || [ "${1:-}" = "build-assets" ]; then     # only needed to change the 3D character or places
  .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements-3d.txt
  .venv/bin/python blender/fetch_sources.py
  [ "$1" = "setup-3d" ] && exit 0
  .venv/bin/python library/panos.py build          # each step skips what already exists
  .venv/bin/python blender/sets.py
  .venv/bin/python blender/people.py
  .venv/bin/python blender/props.py
  .venv/bin/python blender/takes.py
  exec .venv/bin/python library/catalogue.py
fi
exec .venv/bin/python -m studio "$@"

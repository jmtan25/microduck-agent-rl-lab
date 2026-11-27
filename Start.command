#!/bin/sh
set -eu
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$PROJECT_DIR"
if [ -n "${MICRODUCK_PYTHON:-}" ]; then
  LAB_PYTHON="$MICRODUCK_PYTHON"
elif [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
  LAB_PYTHON="$PROJECT_DIR/.venv/bin/python"
else
  LAB_PYTHON=python3
fi
"$LAB_PYTHON" -c 'import sys; assert sys.version_info >= (3,11), "Python 3.11+ required"'
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$LAB_PYTHON" -m microduck_lab.cli serve --open "$@"

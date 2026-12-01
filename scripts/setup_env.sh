#!/usr/bin/env bash
# Set up a fresh machine: virtual environment, dependencies, installation check.
#   scripts/setup_env.sh                 everything (simulator + analysis + tests)
#   EXTRAS=dev scripts/setup_env.sh      simulator and tests only
#   PYTHON=python3.12 scripts/setup_env.sh
# Safe to run again: an existing .venv is reused.
#
# PyTorch comes from PyPI with its default CUDA build. If the check at the end reports
# "GPU none visible" on a GPU machine, install the PyTorch wheel matching the CUDA
# driver into .venv (selector: https://pytorch.org/get-started/locally/) and re-run.
set -euo pipefail
cd "$(dirname "$0")/.."   # repository root

PYTHON=${PYTHON:-python3}
EXTRAS=${EXTRAS:-analysis,dev}

if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
  echo "$PYTHON is $("$PYTHON" --version 2>&1); WirelessNN needs Python 3.10 or newer." >&2
  for p in python3.13 python3.12 python3.11 python3.10; do
    if command -v "$p" >/dev/null; then echo "Try: PYTHON=$p $0" >&2; break; fi
  done
  exit 1
fi
if [[ -x .venv/bin/python ]] && ! .venv/bin/python -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  echo ".venv was made with an older Python; remove it (rm -r .venv) and run this again." >&2
  exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
  echo "creating .venv with $($PYTHON --version)"
  "$PYTHON" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[$EXTRAS]"

echo
.venv/bin/python scripts/check_install.py

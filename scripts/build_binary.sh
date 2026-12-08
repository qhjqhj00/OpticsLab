#!/usr/bin/env bash
set -euo pipefail

# Build a self-contained single-file native binary `./dist/opticslab-env` with Nuitka.
# Zero runtime Python/venv/pip dependencies required by the end user.
#
# Usage:
#   ./scripts/build_binary.sh
#   PYTHON_BIN=~/miniconda3/envs/optics/bin/python ./scripts/build_binary.sh

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PATH="$(dirname "$(command -v "$PYTHON_BIN")"):$PATH"
OUT_DIR="${OUT_DIR:-$ROOT/dist}"
OUT_NAME="${OUT_NAME:-opticslab-env}"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$ROOT/opticslab/__init__.py")"
[ -n "$VERSION" ] || { echo "[build_binary] cannot read __version__ from opticslab/__init__.py" >&2; exit 1; }

mkdir -p "$OUT_DIR"

echo "[build_binary] Root: $ROOT"
echo "[build_binary] Python: $("$PYTHON_BIN" --version)"
echo "[build_binary] Nuitka: $("$PYTHON_BIN" -m nuitka --version 2>/dev/null | sed -n 1p)"
echo "[build_binary] OpticsLab version: $VERSION"

cd "$ROOT"

if [[ "${CLEAN_BUILD:-0}" == "1" ]]; then
  rm -rf "$OUT_DIR/__main__.build" "$OUT_DIR/__main__.dist" "$OUT_DIR/__main__.onefile-build"
fi

"$PYTHON_BIN" -m nuitka \
  --onefile \
  --standalone \
  --static-libpython=no \
  --assume-yes-for-downloads \
  --jobs="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)" \
  --onefile-tempdir-spec="{CACHE_DIR}/opticslab-env/${VERSION}" \
  --output-dir="$OUT_DIR" \
  --output-filename="$OUT_NAME" \
  --include-package=opticslab \
  --include-module=opticslab._nuitka_preload \
  --include-raw-dir="$ROOT/opticslab/assets=opticslab/assets" \
  --nofollow-import-to="*.tests" \
  --nofollow-import-to="numpy.tests" \
  --nofollow-import-to="numpy.testing.tests" \
  --nofollow-import-to="scipy.tests" \
  --nofollow-import-to="scipy.io" \
  --nofollow-import-to="scipy.cluster" \
  --nofollow-import-to="scipy.odr" \
  --nofollow-import-to=sympy \
  --nofollow-import-to=mpmath \
  --nofollow-import-to=pandas \
  --nofollow-import-to=pydantic \
  --nofollow-import-to=pydantic_core \
  --nofollow-import-to=openai \
  --nofollow-import-to=httpx \
  --nofollow-import-to=anyio \
  --nofollow-import-to=PIL \
  --nofollow-import-to=torch \
  --nofollow-import-to=numba \
  --nofollow-import-to=Cython \
  --nofollow-import-to=matplotlib \
  --nofollow-import-to=tkinter \
  --nofollow-import-to=pytest \
  --nofollow-import-to=IPython \
  --nofollow-import-to=jupyter \
  --nofollow-import-to=docutils \
  "$ROOT/opticslab/__main__.py"

chmod +x "$OUT_DIR/$OUT_NAME"
ls -lh "$OUT_DIR/$OUT_NAME"
echo "[build_binary] Done! Test with: $OUT_DIR/$OUT_NAME doctor"

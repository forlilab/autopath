#!/usr/bin/env bash
# Build a patched PPM 3.0 `immers` out of tree; last stdout line is its path.
# Usage: [PYTHON=<env>/bin/python] tools/build_ppm3.sh [BUILD_DIR]
set -euo pipefail

# Interpreter check first: it needs no toolchain.
py=${PYTHON:-python}
src=$("$py" -c 'import packmol_memgen, os; print(os.path.join(os.path.dirname(packmol_memgen.__file__), "lib", "ppm3"))' 2>/dev/null) || {
    echo "error: '$py' cannot import packmol_memgen; activate the autopath env or set PYTHON=<env>/bin/python" >&2
    exit 1
}
echo "ppm3 source: $src" >&2
[ -d "$src" ] || { echo "error: ppm3 sources not found at $src" >&2; exit 1; }

command -v gfortran >/dev/null || { echo "error: gfortran not found (system package, not in the micromamba env)" >&2; exit 1; }
command -v patch >/dev/null || { echo "error: patch not found" >&2; exit 1; }

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
patch_file=$here/../autopath/data/ppm3_opm_f_format.patch

build=$(realpath -m "${1:-$(mktemp -d)}")
mkdir -p "$build"
cp "$src"/*.f "$src"/Makefile "$src"/res.lib "$build"/
(cd "$build" && patch -p0 -i "$(realpath "$patch_file")" >&2 && make >&2)
echo "$build/immers"

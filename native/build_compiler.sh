#!/bin/sh
# Build the standalone SpaceLang compiler (`native/compiler`, no Python required at runtime).
# Generates `spc_blob.h` inside a temporary include directory so `native/` stays clean.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$here/.." && pwd)
csrc="$root/csrc"
cxx=${CXX:-g++}
py=${PYTHON:-python3}
if ! command -v "$py" >/dev/null 2>&1; then
    py=python
fi

tmp_inc=$(mktemp -d)
trap 'rm -rf "$tmp_inc"' EXIT

PYTHONPATH="$root" "$py" -S -m spacelang.main compile-py "$here/spc.py" "$here/spc.sp"
PYTHONPATH="$root" "$py" -S "$here/make_blob.py" "$here/spc.sp" "$tmp_inc/spc_blob.h"

if [ "$(uname -s)" = "Darwin" ]; then
    "$cxx" -O2 -std=c++20 -I"$tmp_inc" -I"$csrc" -o "$here/compiler" "$here/compiler.cpp"
else
    "$cxx" -O2 -std=c++20 -I"$tmp_inc" -I"$csrc" -static -o "$here/compiler" "$here/compiler.cpp" \
        || "$cxx" -O2 -std=c++20 -I"$tmp_inc" -I"$csrc" -o "$here/compiler" "$here/compiler.cpp"
fi
echo "built $here/compiler"

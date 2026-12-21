#!/bin/sh
# Build the standalone SpaceLang runner (no Python required at runtime).
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
csrc="$here/../csrc"
cxx=${CXX:-g++}
if [ "$(uname -s)" = "Darwin" ]; then
    "$cxx" -O2 -std=c++20 -I"$csrc" -o "$here/spvm" "$here/spvm.cpp"
else
    "$cxx" -O2 -std=c++20 -I"$csrc" -static -o "$here/spvm" "$here/spvm.cpp" \
        || "$cxx" -O2 -std=c++20 -I"$csrc" -o "$here/spvm" "$here/spvm.cpp"
fi
echo "built $here/spvm"

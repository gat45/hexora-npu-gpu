#!/bin/sh
# Experimental compile only; no FastRPC ABI or skeleton changes.
set -eu
: "${HEXAGON_CC:?set path to Qualcomm hexagon-clang}"
: "${1:?provide a new output directory outside saved builds}"
test ! -e "$1" || { echo "output directory already exists" >&2; exit 1; }
mkdir -p "$1"
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
"$HEXAGON_CC" -mcpu=v81 -mhvx=v81 -mhvx-length=128b -O3 -std=c11 \
    -fno-fast-math -ffp-contract=off -c "$here/q4_adaptive.c" -o "$1/q4_adaptive_v81.o"

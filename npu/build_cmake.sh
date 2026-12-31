#!/bin/sh
set -eu
: "${1:?new output directory required}"
: "${HEXAGON_TOOLCHAIN:?path to the v81 CMake toolchain}"
: "${HEXAGON_SDK:?SDK root}"
: "${HEXAGON_TOOLS:?toolchain root}"
mkdir "$1"
cmake -S "$(dirname "$0")" -B "$1" "-DCMAKE_TOOLCHAIN_FILE=$HEXAGON_TOOLCHAIN" \
  "-DHEXAGON_SDK_ROOT=$HEXAGON_SDK" "-DHEXAGON_TOOLS_ROOT=$HEXAGON_TOOLS" \
  -DDSP_VERSION=v81 -DCMAKE_BUILD_TYPE=Release
cmake --build "$1" -j4

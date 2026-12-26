#!/bin/sh
set -e
cmake -S /mnt/i/hexora/moteur/npu -B /mnt/i/hexora/moteur/npu/cmake-build \
  -DCMAKE_TOOLCHAIN_FILE=/mnt/e/temp/opencode/audit-repos/Mobiinfer-Android/ggml/src/ggml-hexagon/htp/cmake-toolchain.cmake \
  -DHEXAGON_SDK_ROOT=/mnt/d/oneplus/6.6.0.0 \
  -DHEXAGON_TOOLS_ROOT=/mnt/d/oneplus/6.6.0.0/tools/HEXAGON_Tools/19.0.07 \
  -DDSP_VERSION=v81 -DCMAKE_BUILD_TYPE=Release
cmake --build /mnt/i/hexora/moteur/npu/cmake-build -j4
ls -l /mnt/i/hexora/moteur/npu/cmake-build/*.so

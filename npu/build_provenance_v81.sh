#!/bin/sh
# SDK paths explicit, output directory must be new. No in-place builds.
set -eu
: "${HEXAGON_SDK:?set Hexagon SDK root}"
: "${HEXAGON_TOOLS:?set Hexagon tools root}"
: "${1:?set NEW output directory}"
test ! -e "$1" || { echo "Refusing existing output directory" >&2; exit 1; }
mkdir -p "$1"
OUT=$(cd "$1" && pwd)
SRC=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
T="$HEXAGON_TOOLS"
S="$HEXAGON_SDK"
CC="$T/Tools/bin/hexagon-clang"
set -- -DHX_GROUP_RPC -DHX_DENSE_BATCH -mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -flto -Wall -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2
"$CC" "$@" -I"$SRC/gen" -I"$S/rtos/qurt/computev81/include" -I"$S/rtos/qurt/computev81/include/qurt" -I"$S/rtos/qurt/computev81/include/posix" -I"$S/ipc/fastrpc/rtld/ship/toolv21_v81" -I"$S/incs" -I"$S/incs/stddef" -I"$S/ipc/fastrpc/incs" -c "$SRC/gen/hexora_npu_skel.c" -o "$OUT/skel.o"
"$CC" "$@" -I"$SRC/gen" -I"$S/rtos/qurt/computev81/include" -I"$S/rtos/qurt/computev81/include/qurt" -I"$S/rtos/qurt/computev81/include/posix" -I"$S/ipc/fastrpc/rtld/ship/toolv21_v81" -I"$S/incs" -I"$S/incs/stddef" -I"$S/ipc/fastrpc/incs" -c "$SRC/hexora_npu_impl.c" -o "$OUT/impl.o"
"$CC" "$@" -shared -Wl,--no-threads -Wl,-Bsymbolic -Wl,-L"$T/Tools/target/hexagon/lib/v81/G0/pic" -Wl,-L"$T/Tools/target/hexagon/lib/" -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=free -Wl,--wrap=realloc -Wl,--wrap=memalign -Wl,-soname,libhexora_npu_skel.so "$OUT/skel.o" "$OUT/impl.o" -lc -o "$OUT/libhexora_npu_skel.so"
cd "$OUT"
sha256sum impl.o skel.o libhexora_npu_skel.so > SHA256SUMS

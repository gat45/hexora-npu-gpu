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
mkdir "$OUT/gen"
: "${QAIC:?set QAIC path}"
"$QAIC" -I"$S/incs" -I"$S/incs/stddef" -I"$S/ipc/fastrpc/incs" -o "$OUT/gen" "$SRC/hexora_npu.idl"
set -- -DHX_DENSE_BATCH -DHX_GROUP_RPC -mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -flto -Wall -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2
"$CC" "$@" -I"$OUT/gen" -I"$S/rtos/qurt/computev81/include" -I"$S/rtos/qurt/computev81/include/qurt" -I"$S/rtos/qurt/computev81/include/posix" -I"$S/ipc/fastrpc/rtld/ship/toolv21_v81" -I"$S/incs" -I"$S/incs/stddef" -I"$S/ipc/fastrpc/incs" -c "$OUT/gen/hexora_npu_skel.c" -o "$OUT/skel.o"
"$CC" "$@" -I"$OUT/gen" -I"$S/rtos/qurt/computev81/include" -I"$S/rtos/qurt/computev81/include/qurt" -I"$S/rtos/qurt/computev81/include/posix" -I"$S/ipc/fastrpc/rtld/ship/toolv21_v81" -I"$S/incs" -I"$S/incs/stddef" -I"$S/ipc/fastrpc/incs" -c "$SRC/hexora_npu_impl.c" -o "$OUT/impl.o"
"$CC" "$@" -shared -Wl,--no-threads -Wl,-Bsymbolic -Wl,-L"$T/Tools/target/hexagon/lib/v81/G0/pic" -Wl,-L"$T/Tools/target/hexagon/lib/" -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=free -Wl,--wrap=realloc -Wl,--wrap=memalign -Wl,-soname,libhexora_npu_skel.so "$OUT/skel.o" "$OUT/impl.o" -lc -o "$OUT/libhexora_npu_skel.so"
# Optional companion Android client, using the same generated ABI.
if [ -n "${ANDROID_CC:-}" ]; then
    : "${CDSPRPC_LIB:?set full path to Android libcdsprpc.so}"
    "$ANDROID_CC" -DHX_DENSE_BATCH -DHX_GROUP_RPC -O2 -fPIC -shared -I"$OUT/gen" -I"$S/incs" -I"$S/incs/stddef" -I"$S/ipc/fastrpc/incs" -I"$S/ipc/fastrpc/rpcmem/inc" "$SRC/hexora_npu_client.c" "$OUT/gen/hexora_npu_stub.c" "$CDSPRPC_LIB" -o "$OUT/libhexora_npu_client.so"
fi

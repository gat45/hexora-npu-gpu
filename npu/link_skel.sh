#!/bin/sh
set -eu
T=${HEXAGON_TOOLS:?tools root}
OUT=${1:?directory with fresh v81 objects}
test ! -e "$OUT/libhexora_npu_skel.so" || exit 1
FLAGS="-mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -flto -Wall -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2"
"$T/Tools/bin/hexagon-clang" $FLAGS -Wl,--no-threads -shared -Wl,-Bsymbolic -Wl,-L"$T/Tools/target/hexagon/lib/v81/G0/pic" -Wl,-L"$T/Tools/target/hexagon/lib/" -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=free -Wl,--wrap=realloc -Wl,--wrap=memalign -Wl,-soname,libhexora_npu_skel.so "$OUT/skel.o" "$OUT/impl.o" -lc -o "$OUT/libhexora_npu_skel.so"
ls -l "$OUT/libhexora_npu_skel.so"

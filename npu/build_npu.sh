#!/bin/sh
set -e
T=/mnt/d/oneplus/6.6.0.0/tools/HEXAGON_Tools/19.0.07
S=/mnt/d/oneplus/6.6.0.0
OUT=/mnt/i/hexora/moteur/npu/build
FLAGS="-DHX_DENSE_BATCH -DHX_GROUP_RPC -mcpu=v81 -mv81 -mhvx=v81 -mhmx -fvectorize -flto -Wall -fno-zero-initialized-in-bss -G0 -fdata-sections -fpic -mllvm -enable-xqf-gen=true -O2"
INC="-I/mnt/i/hexora/moteur/npu/gen -I$S/rtos/qurt/computev81/include -I$S/rtos/qurt/computev81/include/qurt -I$S/rtos/qurt/computev81/include/posix -I$S/ipc/fastrpc/rtld/ship/toolv21_v81 -I$S/incs -I$S/incs/stddef -I$S/ipc/fastrpc/incs"
"$T/Tools/bin/hexagon-clang" $FLAGS $INC -c /mnt/i/hexora/moteur/npu/gen/hexora_npu_skel.c -o "$OUT/skel.o"
"$T/Tools/bin/hexagon-clang" $FLAGS $INC -c /mnt/i/hexora/moteur/npu/hexora_npu_impl.c -o "$OUT/impl.o"
"$T/Tools/bin/hexagon-clang" $FLAGS -shared -Wl,-Bsymbolic -Wl,-L"$T/Tools/target/hexagon/lib/v81/G0/pic" -Wl,-L"$T/Tools/target/hexagon/lib/" -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=free -Wl,--wrap=realloc -Wl,--wrap=memalign -Wl,-soname,libhexora_npu_skel.so "$OUT/skel.o" "$OUT/impl.o" -lc -o "$OUT/libhexora_npu_skel.so"
ls -l "$OUT/libhexora_npu_skel.so"




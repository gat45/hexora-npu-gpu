#!/bin/sh
OBJ=/mnt/d/oneplus/6.6.0.0/tools/HEXAGON_Tools/19.0.07/Tools/bin/hexagon-llvm-objdump
SO=/mnt/i/hexora/moteur/npu/build/libhexora_npu_skel.so
$OBJ -d $SO | awk '/<tiled_matvec_hvx>:/{f=1} f{print} f&&/^$/{exit}' > /mnt/i/hexora/moteur/npu/test/hvx.s
wc -l /mnt/i/hexora/moteur/npu/test/hvx.s

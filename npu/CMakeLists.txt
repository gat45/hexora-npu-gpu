cmake_minimum_required(VERSION 3.22.2)
project(hexora_npu C)

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)
include_directories(
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/gen
)

set(SKEL_LIB libhexora_npu_skel.so)
add_library(hexora_npu SHARED hexora_npu_impl.c hexora_npu_skel.c)
set_target_properties(hexora_npu PROPERTIES OUTPUT_NAME hexora_npu_skel PREFIX "lib")
build_idl(hexora_npu.idl hexora_npu)

target_compile_definitions(hexora_npu PRIVATE HX_GROUP_RPC HX_DENSE_BATCH)

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

add_library(ck_builder STATIC
    static_tests/grouped_conv_2d_fwd_xdl_f32.cpp
    static_tests/grouped_conv_2d_fwd_xdl_v3_f32.cpp
    static_tests/grouped_conv_2d_fwd_xdl_large_tensor_f32.cpp
    static_tests/grouped_conv_2d_fwd_wmma_f32.cpp
    static_tests/grouped_conv_2d_fwd_dl_f32.cpp
    static_tests/grouped_conv_fwd_xdl_test.cpp
    static_tests/grouped_conv_fwd_xdl_bilinear_test.cpp
    static_tests/grouped_conv_fwd_xdl_binary_test.cpp
)
set_target_properties(ck_builder PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(ck_builder PRIVATE -DCK_EXPERIMENTAL_BUILDER)
target_include_directories(ck_builder PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
find_package(composable_kernel 1.0.0 COMPONENTS device_conv_operations)
target_link_libraries(ck_builder composable_kernel::device_conv_operations)

# This static library contains a large amount of GPU code that will benefit from offload-compress if it's available
check_cxx_compiler_flag("--offload-compress -x hip" CXX_COMPILER_SUPPORTS_OFFLOAD_COMPRESS)
if(CXX_COMPILER_SUPPORTS_OFFLOAD_COMPRESS)
    target_compile_options(ck_builder PRIVATE --offload-compress)
endif()
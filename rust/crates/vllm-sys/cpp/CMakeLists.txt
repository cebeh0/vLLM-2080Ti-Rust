# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Builds libvllm_shim.so: the C ABI between Rust and libtorch of the
# reference image (torch 2.14.0+cu130). CMAKE_PREFIX_PATH must point to
# <torch>/share/cmake; vllm-sys/build.rs sets it.

cmake_minimum_required(VERSION 3.26)
project(vllm_shim LANGUAGES CXX)

find_package(Torch REQUIRED)
if(NOT Torch_VERSION VERSION_EQUAL "2.14.0")
  message(FATAL_ERROR "libtorch ${Torch_VERSION} found, the reference uses 2.14.0")
endif()

add_library(vllm_shim SHARED src/shim.cpp)
target_include_directories(vllm_shim PUBLIC include)
target_compile_features(vllm_shim PRIVATE cxx_std_20)
target_compile_options(vllm_shim PRIVATE -Wall -Wextra -Werror)
separate_arguments(VLLM_TORCH_CXX_FLAGS UNIX_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(vllm_shim PRIVATE ${VLLM_TORCH_CXX_FLAGS})
target_link_libraries(vllm_shim PRIVATE ${TORCH_LIBRARIES} ${CMAKE_DL_LIBS})
set_target_properties(vllm_shim PROPERTIES INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib")

install(TARGETS vllm_shim LIBRARY DESTINATION lib)

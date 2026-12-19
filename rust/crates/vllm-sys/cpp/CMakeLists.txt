# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Builds, against libtorch of the reference image (torch 2.14.0+cu130):
#   libvllm_shim.so       C ABI between Rust and libtorch
#   libvllm_sm75_fork.so  the fork's SM75 GDN and QSA-paged extensions without
#                         their pybind11 block, registered as torch operators
# CMAKE_PREFIX_PATH must point to <torch>/share/cmake and VLLM_FORK_SOURCE_DIR
# to docker/sm75/qwen4 of the fork; vllm-sys/build.rs sets both.

cmake_minimum_required(VERSION 3.26)
project(vllm_shim LANGUAGES CXX)

find_package(Torch REQUIRED)
if(NOT Torch_VERSION VERSION_EQUAL "2.14.0")
  message(FATAL_ERROR "libtorch ${Torch_VERSION} found, the reference uses 2.14.0")
endif()
find_package(CUDAToolkit 13.0 REQUIRED)
separate_arguments(VLLM_TORCH_CXX_FLAGS UNIX_COMMAND "${TORCH_CXX_FLAGS}")

add_library(vllm_shim SHARED src/shim.cpp)
target_include_directories(vllm_shim PUBLIC include)
target_compile_features(vllm_shim PRIVATE cxx_std_20)
target_compile_options(vllm_shim PRIVATE -Wall -Wextra -Werror ${VLLM_TORCH_CXX_FLAGS})
# cudart: cudaGetDriverEntryPointByVersion for the driver API (no libcuda link).
target_link_libraries(vllm_shim PRIVATE ${TORCH_LIBRARIES} CUDA::cudart ${CMAKE_DL_LIBS})
set_target_properties(vllm_shim PROPERTIES INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib")
install(TARGETS vllm_shim LIBRARY DESTINATION lib)

# --- Fork extensions ---------------------------------------------------------
#
# The image builds them with torch.utils.cpp_extension.load() from
# docker/sm75/qwen4/build-sm75.py. The nvcc command below repeats the flags of
# the build.ninja that load() writes in the reference image, in the same order.
# Only the PYBIND11_MODULE block at the end of each file is cut off; it is the
# only code that needs Python. The SASS of both builds is compared in
# vllm-sys/tests/fork_ops.rs.

set(VLLM_FORK_SOURCE_DIR "" CACHE PATH "docker/sm75/qwen4 directory of the fork")
find_package(Python3 3.12 EXACT REQUIRED COMPONENTS Development.Module)

function(vllm_fork_cuda_object out_var source expected_sha256 extension_name)
  set(src "${VLLM_FORK_SOURCE_DIR}/${source}")
  if(NOT EXISTS "${src}")
    message(FATAL_ERROR "fork source ${src} not found; set VLLM_FORK_SOURCE_DIR")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}")
  file(SHA256 "${src}" actual_sha256)
  if(NOT actual_sha256 STREQUAL expected_sha256)
    message(FATAL_ERROR "${src}: SHA-256 ${actual_sha256}, expected ${expected_sha256} (v0.3.5-post8)")
  endif()
  file(READ "${src}" content)
  string(FIND "${content}" "PYBIND11_MODULE(" pybind_pos)
  if(pybind_pos EQUAL -1)
    message(FATAL_ERROR "${src}: no PYBIND11_MODULE block")
  endif()
  string(SUBSTRING "${content}" 0 ${pybind_pos} stripped)
  set(generated "${CMAKE_CURRENT_BINARY_DIR}/fork/${source}")
  set(previous "")
  if(EXISTS "${generated}")
    file(READ "${generated}" previous)
  endif()
  if(NOT previous STREQUAL stripped)
    file(WRITE "${generated}" "${stripped}")
  endif()

  set(object "${CMAKE_CURRENT_BINARY_DIR}/fork/${source}.o")
  add_custom_command(
    OUTPUT "${object}"
    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
      -DTORCH_EXTENSION_NAME=${extension_name} -DTORCH_API_INCLUDE_EXTENSION_H
      -isystem "${TORCH_INSTALL_PREFIX}/include"
      -isystem "${TORCH_INSTALL_PREFIX}/include/torch/csrc/api/include"
      -isystem "${CUDAToolkit_INCLUDE_DIRS}"
      -isystem "${Python3_INCLUDE_DIRS}"
      -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__
      -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__
      --expt-relaxed-constexpr -gencode=arch=compute_75,code=sm_75
      --compiler-options -fPIC -O3 ${ARGN} -std=c++20
      -c "${generated}" -o "${object}"
    DEPENDS "${generated}"
    COMMENT "nvcc ${source} (fork, without pybind11 block)"
    VERBATIM)
  set(${out_var} "${object}" PARENT_SCOPE)
endfunction()

vllm_fork_cuda_object(gdn_object gdn_checkpoints.cu
  42d59d6ab90f98db82b7cf13b1370e80cfbaac17215fc7bf1faa104dc0d25744
  qwen4_sm75_gdn -DQWEN4_SM75_GDN_COLS=1)
vllm_fork_cuda_object(qsa_paged_object qsa_sm75_paged.cu
  6052e5730b641ae05988e6e09a35af6dca68fa72203356fdc61cc4774b2e246d
  qwen4_sm75_qsa_paged --use_fast_math)

add_library(vllm_sm75_fork SHARED src/sm75_fork_ops.cpp "${gdn_object}" "${qsa_paged_object}")
target_compile_features(vllm_sm75_fork PRIVATE cxx_std_20)
target_compile_options(vllm_sm75_fork PRIVATE -Wall -Wextra -Werror ${VLLM_TORCH_CXX_FLAGS})
target_link_libraries(vllm_sm75_fork PRIVATE ${TORCH_LIBRARIES} CUDA::cudart)
# Fails the link if the cut-down sources still reference Python.
target_link_options(vllm_sm75_fork PRIVATE -Wl,--no-undefined)
set_target_properties(vllm_sm75_fork PROPERTIES INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib")
install(TARGETS vllm_sm75_fork LIBRARY DESTINATION lib)

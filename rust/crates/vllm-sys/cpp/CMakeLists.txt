# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Builds, against libtorch of the reference image (torch 2.14.0+cu130):
#   libvllm_shim.so       C ABI between Rust and libtorch, plus NCCL 2.31.2 of
#                         the image for the TP collectives
#   libvllm_sm75_fork.so  the fork's SM75 GDN and QSA-paged extensions without
#                         their pybind11 block, registered as torch operators
#   libvllm_sm75_flashqla.so  the fork's legacy FlashQLA GDN extension
#                         (flash_qla_legacy_gdn) the same way; a library of its
#                         own because it defines the same host functions
#                         (gdn_forward, gdn_forward_varlen) as the GDN above
#   libflashinfer_<m>.so  FlashInfer 0.7.3 TVM-FFI modules norm, sampling, topk,
#                         pcie_ipc_comm, built ahead of time from the sources
#                         FlashInfer JIT-compiles in the reference
# CMAKE_PREFIX_PATH must point to <torch>/share/cmake, VLLM_FORK_SOURCE_DIR
# to docker/sm75/qwen4 and VLLM_FLASHQLA_SOURCE_DIR to
# tools/flashqla_sm75_patches of the fork; vllm-sys/build.rs sets all three.

cmake_minimum_required(VERSION 3.26)
project(vllm_shim LANGUAGES CXX)

find_package(Torch REQUIRED)
if(NOT Torch_VERSION VERSION_EQUAL "2.14.0")
  message(FATAL_ERROR "libtorch ${Torch_VERSION} found, the reference uses 2.14.0")
endif()
find_package(CUDAToolkit 13.0 REQUIRED)
separate_arguments(VLLM_TORCH_CXX_FLAGS UNIX_COMMAND "${TORCH_CXX_FLAGS}")
# $cuda_home/include as in the build.ninja files of the reference
# (CUDAToolkit_INCLUDE_DIRS is a list that also holds include/cccl).
get_filename_component(VLLM_CUDA_HOME "${CUDAToolkit_BIN_DIR}" DIRECTORY)
set(VLLM_CUDA_INCLUDE "${VLLM_CUDA_HOME}/include")

# site-packages of the reference image (torch, tvm_ffi and flashinfer live there).
get_filename_component(VLLM_SITE_PACKAGES "${TORCH_INSTALL_PREFIX}" DIRECTORY)
set(VLLM_TVM_FFI_DIR "${VLLM_SITE_PACKAGES}/tvm_ffi")
set(VLLM_FLASHINFER_DATA "${VLLM_SITE_PACKAGES}/flashinfer/data")
foreach(dist apache_tvm_ffi-0.1.11 flashinfer_python-0.7.3)
  if(NOT IS_DIRECTORY "${VLLM_SITE_PACKAGES}/${dist}.dist-info")
    message(FATAL_ERROR "${dist} not found in ${VLLM_SITE_PACKAGES} (the reference image has it)")
  endif()
endforeach()
add_library(vllm_tvm_ffi SHARED IMPORTED)
set_target_properties(vllm_tvm_ffi PROPERTIES
  IMPORTED_LOCATION "${VLLM_TVM_FFI_DIR}/lib/libtvm_ffi.so"
  INTERFACE_INCLUDE_DIRECTORIES "${VLLM_TVM_FFI_DIR}/include")

# NCCL 2.31.2 of the image (nvidia-nccl-cu13). libtorch_cuda already depends on
# this file; vLLM's pynccl loads it by soname into the same process.
set(VLLM_NCCL_DIR "${VLLM_SITE_PACKAGES}/nvidia/nccl")
set(VLLM_NCCL_SHA256 "78103983bb558aef7277a0c05a9a5963e619a69f6e77ece3c449fb045a3368d4")
file(SHA256 "${VLLM_NCCL_DIR}/lib/libnccl.so.2" vllm_nccl_sha256)
if(NOT vllm_nccl_sha256 STREQUAL VLLM_NCCL_SHA256)
  message(FATAL_ERROR "${VLLM_NCCL_DIR}/lib/libnccl.so.2 has sha256 ${vllm_nccl_sha256}, "
                      "the reference image has ${VLLM_NCCL_SHA256}")
endif()
add_library(vllm_nccl SHARED IMPORTED)
set_target_properties(vllm_nccl PROPERTIES
  IMPORTED_LOCATION "${VLLM_NCCL_DIR}/lib/libnccl.so.2"
  INTERFACE_INCLUDE_DIRECTORIES "${VLLM_NCCL_DIR}/include")

add_library(vllm_shim SHARED src/shim.cpp)
target_include_directories(vllm_shim PUBLIC include)
target_compile_features(vllm_shim PRIVATE cxx_std_20)
target_compile_options(vllm_shim PRIVATE -Wall -Wextra -Werror ${VLLM_TORCH_CXX_FLAGS})
# cudart: cudaGetDriverEntryPointByVersion for the driver API (no libcuda link).
# libtvm_ffi: calls into the FlashInfer modules (TVM-FFI ABI, no Python).
# libnccl: TP collectives (pynccl of the reference).
target_link_libraries(vllm_shim PRIVATE ${TORCH_LIBRARIES} CUDA::cudart vllm_tvm_ffi vllm_nccl
                      ${CMAKE_DL_LIBS})
set_target_properties(vllm_shim PROPERTIES
  INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib;${VLLM_TVM_FFI_DIR}/lib;${VLLM_NCCL_DIR}/lib")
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
set(VLLM_FLASHQLA_SOURCE_DIR "" CACHE PATH "tools/flashqla_sm75_patches directory of the fork")
find_package(Python3 3.12 EXACT REQUIRED COMPONENTS Development.Module)

# vllm_fork_cuda_object(<out_var> <source_dir> <source> <sha256> <extension> [nvcc flags...])
function(vllm_fork_cuda_object out_var source_dir source expected_sha256 extension_name)
  set(src "${source_dir}/${source}")
  if(NOT EXISTS "${src}")
    message(FATAL_ERROR "fork source ${src} not found; set VLLM_FORK_SOURCE_DIR and VLLM_FLASHQLA_SOURCE_DIR")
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
      -isystem "${VLLM_CUDA_INCLUDE}"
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

vllm_fork_cuda_object(gdn_object "${VLLM_FORK_SOURCE_DIR}" gdn_checkpoints.cu
  42d59d6ab90f98db82b7cf13b1370e80cfbaac17215fc7bf1faa104dc0d25744
  qwen4_sm75_gdn -DQWEN4_SM75_GDN_COLS=1)
vllm_fork_cuda_object(qsa_paged_object "${VLLM_FORK_SOURCE_DIR}" qsa_sm75_paged.cu
  6052e5730b641ae05988e6e09a35af6dca68fa72203356fdc61cc4774b2e246d
  qwen4_sm75_qsa_paged --use_fast_math)

add_library(vllm_sm75_fork SHARED src/sm75_fork_ops.cpp "${gdn_object}" "${qsa_paged_object}")
target_compile_features(vllm_sm75_fork PRIVATE cxx_std_20)
target_compile_options(vllm_sm75_fork PRIVATE -Wall -Wextra -Werror ${VLLM_TORCH_CXX_FLAGS})
target_link_libraries(vllm_sm75_fork PRIVATE ${TORCH_LIBRARIES} CUDA::cudart)
# Fails the link if the cut-down sources still reference Python.
# gdn_checkpoints.cu asks the environment for the warps per block; the launcher
# sets them for the reference, __wrap_getenv in sm75_fork_ops.cpp for the port.
target_link_options(vllm_sm75_fork PRIVATE -Wl,--no-undefined -Wl,--wrap=getenv)
set_target_properties(vllm_sm75_fork PROPERTIES INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib")
install(TARGETS vllm_sm75_fork LIBRARY DESTINATION lib)

# docker/sm75/Dockerfile builds flash_qla_legacy_gdn with
# torch.utils.cpp_extension.load(extra_cuda_cflags=["-O3"]) and
# TORCH_CUDA_ARCH_LIST=7.5: the same nvcc command as above without extra flags.
vllm_fork_cuda_object(flashqla_gdn_object "${VLLM_FLASHQLA_SOURCE_DIR}" gdn_forward.cu
  b18d37807e7fa7f31a6026028c49d33e41510613f885f4141525eeeeb384bd79
  flash_qla_legacy_gdn)

add_library(vllm_sm75_flashqla SHARED src/sm75_flashqla_ops.cpp "${flashqla_gdn_object}")
target_compile_features(vllm_sm75_flashqla PRIVATE cxx_std_20)
target_compile_options(vllm_sm75_flashqla PRIVATE -Wall -Wextra -Werror ${VLLM_TORCH_CXX_FLAGS})
target_link_libraries(vllm_sm75_flashqla PRIVATE ${TORCH_LIBRARIES} CUDA::cudart)
target_link_options(vllm_sm75_flashqla PRIVATE -Wl,--no-undefined)
set_target_properties(vllm_sm75_flashqla PROPERTIES INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib")
install(TARGETS vllm_sm75_flashqla LIBRARY DESTINATION lib)

# --- FlashInfer 0.7.3 modules --------------------------------------------------
#
# In the reference FlashInfer JIT-compiles these modules on first use into
# <cache>/flashinfer/0.7.3/75/cached_ops/<module>/ with ninja. The commands
# below repeat the flags of those build.ninja files, in the same order, on
# the same sources of the image. Differences to the reference build:
#   - none in the compile commands; the Python include directory and
#     -DPy_LIMITED_API stay (they are in common_cflags) although no
#     FlashInfer source of these modules includes Python;
#   - the modules link libtvm_ffi explicitly and with -Wl,--no-undefined
#     (the JIT modules resolve TVM-FFI symbols from the already loaded
#     libtvm_ffi of the Python process).
# vllm-sys/tests/flashinfer_ops.rs compares the cubins and results with the
# modules of the reference run.

set(VLLM_FLASHINFER_COMMON_FLAGS
  -DPy_LIMITED_API=0x03090000
  -D_GLIBCXX_USE_CXX11_ABI=1
  -I${VLLM_FLASHINFER_DATA}/cccl/cub
  -I${VLLM_FLASHINFER_DATA}/cccl/libcudacxx/include
  -I${VLLM_FLASHINFER_DATA}/cccl/thrust
  -isystem ${Python3_INCLUDE_DIRS}
  -isystem ${VLLM_CUDA_INCLUDE}
  -isystem ${VLLM_TVM_FFI_DIR}/include
  -isystem ${VLLM_TVM_FFI_DIR}/include
  -isystem ${VLLM_FLASHINFER_DATA}/include
  -isystem ${VLLM_FLASHINFER_DATA}/csrc
  -isystem ${VLLM_FLASHINFER_DATA}/cutlass/include
  -isystem ${VLLM_FLASHINFER_DATA}/cutlass/tools/util/include
  -isystem ${VLLM_FLASHINFER_DATA}/spdlog/include)

set(VLLM_FLASHINFER_CUDA_FLAGS
  ${VLLM_FLASHINFER_COMMON_FLAGS}
  --compiler-options=-fPIC
  --expt-relaxed-constexpr
  -static-global-template-stub=false
  -gencode=arch=compute_75,code=sm_75
  -DFLASHINFER_ENABLE_FP8_E8M0
  -DFLASHINFER_ENABLE_FP4_E2M1
  -std=c++17
  --threads=1
  -use_fast_math
  -Xfatbin=-compress-all
  --compress-mode=size
  -DFLASHINFER_ENABLE_F16
  -DFLASHINFER_ENABLE_BF16
  -DFLASHINFER_ENABLE_FP8_E4M3
  -DFLASHINFER_ENABLE_FP8_E5M2
  -DNDEBUG
  -O3)

# vllm_flashinfer_module(<module> EXTRA <flags...> SOURCES <file> <sha256> ...)
function(vllm_flashinfer_module module)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "EXTRA;SOURCES")
  set(objects "")
  list(LENGTH arg_SOURCES n)
  math(EXPR last "${n} - 1")
  foreach(i RANGE 0 ${last} 2)
    math(EXPR j "${i} + 1")
    list(GET arg_SOURCES ${i} source)
    list(GET arg_SOURCES ${j} expected_sha256)
    set(src "${VLLM_FLASHINFER_DATA}/csrc/${source}")
    file(SHA256 "${src}" actual_sha256)
    if(NOT actual_sha256 STREQUAL expected_sha256)
      message(FATAL_ERROR "${src}: SHA-256 ${actual_sha256}, expected ${expected_sha256} (FlashInfer 0.7.3 of the reference image)")
    endif()
    string(REPLACE ".cu" "" stem "${source}")
    set(object "${CMAKE_CURRENT_BINARY_DIR}/flashinfer/${module}/csrc_${stem}.cuda.o")
    add_custom_command(
      OUTPUT "${object}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/flashinfer/${module}"
      COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" ${VLLM_FLASHINFER_CUDA_FLAGS} ${arg_EXTRA}
        -c "${src}" -o "${object}"
      DEPENDS "${src}"
      COMMENT "nvcc ${source} (FlashInfer ${module})"
      VERBATIM)
    list(APPEND objects "${object}")
  endforeach()
  add_library(flashinfer_${module} SHARED ${objects})
  set_target_properties(flashinfer_${module} PROPERTIES
    LINKER_LANGUAGE CXX
    INSTALL_RPATH "${VLLM_TVM_FFI_DIR}/lib")
  target_link_libraries(flashinfer_${module} PRIVATE CUDA::cudart CUDA::cuda_driver vllm_tvm_ffi)
  target_link_options(flashinfer_${module} PRIVATE -Wl,--no-undefined)
  install(TARGETS flashinfer_${module} LIBRARY DESTINATION lib)
endfunction()

vllm_flashinfer_module(norm
  EXTRA -DENABLE_BF16 -DENABLE_FP8
  SOURCES
    norm.cu a69b52983572a2ee1969e82b1ada607dc2a40cdf5cd3bc805965d0fa3d35af39
    flashinfer_norm_binding.cu 27323677a17d959e37f119873550b348693b55b553dd7cb3f73fbbbb8fa16469)
vllm_flashinfer_module(sampling
  SOURCES
    sampling.cu 41df79df3c8a3ed6a07101c599977d413e9c9e2df555d977ca83f714cc04361c
    renorm.cu 06cc6aa68dbf102333dbc4995473a58468cf765ac5cde0834d481219d6d79340
    flashinfer_sampling_binding.cu 62245ad62d89db7329738f211d66072f355d798d6fb8d54c2f0ce8b8fe670b2e)
vllm_flashinfer_module(topk
  EXTRA -lineinfo
  SOURCES
    topk.cu bb4b75ee2bf89003501713658bb81103fc00b21b48521c661f69095e6003801a
    cub_topk.cu eb62642e467066f9d1d07f3b13f350da6cafbe134e5f9ed24ce8998653efd420
    flashinfer_topk_binding.cu 8a51ea093f9c3b567e782ab58838dafd685fe441bdb34f055a151dff432683fd
    flashinfer_fast_topk_clusters_binding.cu 8568d686b8284deb80bedd4c7682b2a38ef4e644b6f86b4f7c289524eec803a7)
vllm_flashinfer_module(pcie_ipc_comm
  SOURCES
    pcie_ipc_all_reduce.cu b77519bf624179f0e80f42fbc25a56b134fcd84bd4ac19efae698a6555cf49b3)

# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Builds, against libtorch of the reference image (torch 2.14.0+cu130):
#   libvllm_shim.so       C ABI between Rust and libtorch, plus NCCL 2.31.2 of
#                         the image for the TP collectives
#   libvllm_sm75_fork.so  the fork's SM75 GDN and QSA-paged extensions and its
#                         repeatable block selection (v0.3.9) without their
#                         pybind11 block, registered as torch operators
#   libvllm_sm75_flashqla.so  the fork's legacy FlashQLA GDN extension
#                         (flash_qla_legacy_gdn) the same way; a library of its
#                         own because it defines the same host functions
#                         (gdn_forward, gdn_forward_varlen) as the GDN above
#   libvllm_sm75_muse.so  the fork's packed embedding, norm and INT4 products of Muse Glimmer
#                         (v0.3.9), registered as torch operators
#   libflashinfer_<m>.so  FlashInfer 0.7.3 TVM-FFI modules norm, sampling, topk,
#                         pcie_ipc_comm and the attention of Muse Glimmer
#                         (batch_prefill_fp8, batch_prefill_fp8_window), built
#                         ahead of time from the sources FlashInfer
#                         JIT-compiles in the reference
# CMAKE_PREFIX_PATH must point to <torch>/share/cmake, VLLM_FORK_SOURCE_DIR
# to docker/sm75/runtime/qwen4, VLLM_FLASHQLA_SOURCE_DIR to
# tools/flashqla_sm75_patches and VLLM_MUSE_SOURCE_DIR to docker/sm75 of the
# fork; vllm-sys/build.rs sets all four.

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
# docker/sm75/runtime/qwen4/build-sm75.py. The nvcc command below repeats the flags of
# the build.ninja that load() writes in the reference image, in the same order.
# Only the PYBIND11_MODULE block at the end of each file is cut off; it is the
# only code that needs Python. In its place comes cpp/src/<extension>_entry.inc,
# if there is one: a function for an entry point that only the file itself sees.
# The SASS of both builds is compared in vllm-sys/tests/{fork_ops,det_topk}.rs.

set(VLLM_FORK_SOURCE_DIR "" CACHE PATH "docker/sm75/runtime/qwen4 directory of the fork")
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
    message(FATAL_ERROR "${src}: SHA-256 ${actual_sha256}, expected ${expected_sha256} (v0.3.9)")
  endif()
  file(READ "${src}" content)
  string(FIND "${content}" "PYBIND11_MODULE(" pybind_pos)
  if(pybind_pos EQUAL -1)
    message(FATAL_ERROR "${src}: no PYBIND11_MODULE block")
  endif()
  string(SUBSTRING "${content}" 0 ${pybind_pos} stripped)
  set(entry "${CMAKE_CURRENT_SOURCE_DIR}/src/${extension_name}_entry.inc")
  if(EXISTS "${entry}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${entry}")
    file(READ "${entry}" entry_content)
    string(APPEND stripped "${entry_content}")
  endif()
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
# Since v0.3.9: puts the block selection of the QSA indexer into one fixed order.
vllm_fork_cuda_object(qsa_det_topk_object "${VLLM_FORK_SOURCE_DIR}" qsa_det_topk.cu
  9d4c3744e4103eec56f22147c3be3c5e866e6d05ce27b421519f462482be8293
  qsa_det_topk -std=c++20)

add_library(vllm_sm75_fork SHARED src/sm75_fork_ops.cpp "${gdn_object}" "${qsa_paged_object}"
  "${qsa_det_topk_object}")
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

# --- Muse Glimmer: packed embedding, norm and INT4 products ----------------------
#
# docker/sm75/runtime/muse/build.sh of the fork (v0.3.9) makes one library per
# file with the nvcc flags below; the reference calls them through ctypes. The
# port links all into one library behind torch operators. The machine code of
# both builds is compared in vllm-sys/tests/muse_ops.rs.

set(VLLM_MUSE_SOURCE_DIR "" CACHE PATH "docker/sm75 directory of the fork")

# vllm_require_sha256(<file> <sha256> <origin>)
function(vllm_require_sha256 file expected_sha256 origin)
  if(NOT EXISTS "${file}")
    message(FATAL_ERROR "${file} not found (${origin})")
  endif()
  file(SHA256 "${file}" actual_sha256)
  if(NOT actual_sha256 STREQUAL expected_sha256)
    message(FATAL_ERROR "${file}: SHA-256 ${actual_sha256}, expected ${expected_sha256} (${origin})")
  endif()
endfunction()

set(muse_w4a8_header "${VLLM_MUSE_SOURCE_DIR}/runtime/muse/vllm_sm75_muse/w4a8_kernel.h")
vllm_require_sha256("${muse_w4a8_header}"
  a8e561056ad58a1e3fada8bef71f178146b933be3206f6f1cc3a5ed6c0e9fc87 "fork v0.3.9")
set(muse_objects "")
foreach(unit
    norm:693e80d6e3debafe37c1c5a0ce993472a670c721ecb5ce243387b746930e1c4b
    embed:b0ea723a17327123b550548be0714604d4e4eb1b90b26e28f4a400f742e83af5
    w4a8:a3a53b754e2711fecd52341eb74370a409c9f4eaa0d0aee86d5104ffc9b5596a)
  string(REPLACE ":" ";" unit "${unit}")
  list(GET unit 0 name)
  list(GET unit 1 expected_sha256)
  set(src "${VLLM_MUSE_SOURCE_DIR}/runtime/muse/vllm_sm75_muse/${name}.cu")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}")
  vllm_require_sha256("${src}" "${expected_sha256}" "fork v0.3.9")
  set(object "${CMAKE_CURRENT_BINARY_DIR}/fork/muse_${name}.o")
  add_custom_command(
    OUTPUT "${object}"
    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" -O3 -std=c++17 -arch=sm_75 -Xcompiler -fPIC
      -c "${src}" -o "${object}"
    DEPENDS "${src}" "${muse_w4a8_header}"
    COMMENT "nvcc ${name}.cu (Muse Glimmer of the fork)"
    VERBATIM)
  list(APPEND muse_objects "${object}")
endforeach()

add_library(vllm_sm75_muse SHARED src/sm75_muse_ops.cpp ${muse_objects})
target_compile_features(vllm_sm75_muse PRIVATE cxx_std_20)
target_compile_options(vllm_sm75_muse PRIVATE -Wall -Wextra -Werror ${VLLM_TORCH_CXX_FLAGS})
target_link_libraries(vllm_sm75_muse PRIVATE ${TORCH_LIBRARIES} CUDA::cudart)
target_link_options(vllm_sm75_muse PRIVATE -Wl,--no-undefined)
set_target_properties(vllm_sm75_muse PROPERTIES INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib")
install(TARGETS vllm_sm75_muse LIBRARY DESTINATION lib)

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

# vllm_flashinfer_object(<out_var> <module> <name> <source> [nvcc flags...])
function(vllm_flashinfer_object out_var module name src)
  set(object "${CMAKE_CURRENT_BINARY_DIR}/flashinfer/${module}/${name}.cuda.o")
  add_custom_command(
    OUTPUT "${object}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/flashinfer/${module}"
    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" ${VLLM_FLASHINFER_CUDA_FLAGS} ${ARGN}
      -c "${src}" -o "${object}"
    DEPENDS "${src}"
    COMMENT "nvcc ${name} (FlashInfer ${module})"
    VERBATIM)
  set(${out_var} "${object}" PARENT_SCOPE)
endfunction()

# vllm_flashinfer_library(<module> <objects...>)
function(vllm_flashinfer_library module)
  add_library(flashinfer_${module} SHARED ${ARGN})
  set_target_properties(flashinfer_${module} PROPERTIES
    LINKER_LANGUAGE CXX
    INSTALL_RPATH "${VLLM_TVM_FFI_DIR}/lib")
  target_link_libraries(flashinfer_${module} PRIVATE CUDA::cudart CUDA::cuda_driver vllm_tvm_ffi)
  install(TARGETS flashinfer_${module} LIBRARY DESTINATION lib)
endfunction()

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
    vllm_require_sha256("${src}" "${expected_sha256}" "FlashInfer 0.7.3 of the reference image")
    string(REPLACE ".cu" "" stem "${source}")
    vllm_flashinfer_object(object ${module} csrc_${stem} "${src}" ${arg_EXTRA})
    list(APPEND objects "${object}")
  endforeach()
  vllm_flashinfer_library(${module} ${objects})
  target_link_options(flashinfer_${module} PRIVATE -Wl,--no-undefined)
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

# --- FlashInfer attention with FP8 KV (Muse Glimmer) ----------------------------
#
# FlashInfer generates the sources of a batch_prefill module from templates and
# compiles them like the modules above. The route uses two: the attention over
# the whole context and the one with a sliding window, both with an FP16 query
# and FP8 (e4m3) KV of 128-dim heads. The names in the reference's cache are
#   batch_prefill_with_kv_cache_dtype_q_f16_dtype_kv_e4m3_dtype_o_f16_
#   dtype_idx_i32_head_dim_qk_128_head_dim_vo_128_posenc_0_use_swa_<bool>_
#   use_logits_cap_False_f16qk_False_kv_stride_equal
# cpp/flashinfer/*.in hold what FlashInfer's templates give for them, with the
# two values that differ left open. v0.3.8 of the fork patches the scheduler
# (flashinfer-fp8-verify-tile-q.patch); the image this is built in is v0.3.5,
# whose FlashInfer is otherwise the same, so the patch is applied here. Every
# generated file must have the SHA-256 of the file in the reference's cache.
#
# batch_prefill.cu names kernels for Q tiles of 32 rows, which FlashInfer
# compiles for heads of 512 and more dimensions only. The scheduler never picks
# them here, and as in the reference they stay undefined in the library.

set(prefill_patch "${VLLM_MUSE_SOURCE_DIR}/patches/muse/flashinfer-fp8-verify-tile-q.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${prefill_patch}")
vllm_require_sha256("${prefill_patch}"
  f29800f1fe10ee93b5e0fd7f9d42755e1a22418391f81d1306ed740f95e403be "fork v0.3.8")
set(prefill_dir "${CMAKE_CURRENT_BINARY_DIR}/flashinfer/batch_prefill")
set(prefill_patched "${prefill_dir}/patched/flashinfer/data")
file(REMOVE_RECURSE "${prefill_dir}/patched")
file(COPY "${VLLM_FLASHINFER_DATA}/include/flashinfer/attention/scheduler.cuh"
  DESTINATION "${prefill_patched}/include/flashinfer/attention")
file(COPY "${VLLM_FLASHINFER_DATA}/csrc/batch_prefill.cu"
  "${VLLM_FLASHINFER_DATA}/csrc/batch_prefill_paged.cu" DESTINATION "${prefill_patched}/csrc")
find_program(VLLM_PATCH_EXECUTABLE patch REQUIRED)
execute_process(
  COMMAND "${VLLM_PATCH_EXECUTABLE}" "--directory=${prefill_dir}/patched" --strip=1 --batch
    --forward --fuzz=0 "--input=${prefill_patch}"
  OUTPUT_VARIABLE prefill_output ERROR_VARIABLE prefill_output RESULT_VARIABLE prefill_result)
if(NOT prefill_result EQUAL 0)
  message(FATAL_ERROR "${prefill_patch} does not apply: ${prefill_output}")
endif()
set(prefill_scheduler "${prefill_dir}/include/flashinfer/attention/scheduler_muse_tileq_v1.cuh")
configure_file("${prefill_patched}/include/flashinfer/attention/scheduler.cuh"
  "${prefill_scheduler}" COPYONLY)
vllm_require_sha256("${prefill_scheduler}"
  8e5380a24942cb4fb3a4e8817bc99198430753f5f27260220c6e9224aef4f587 "FlashInfer of v0.3.8")

# Fills in <template> like configure_file, which would add a newline at the end.
function(vllm_fill_in template output)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${template}")
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/${template}" content)
  file(CONFIGURE OUTPUT "${output}" CONTENT "${content}" @ONLY)
endfunction()

# vllm_flashinfer_batch_prefill(<module> <sliding window: true|false> <sha256 of
#   the configuration> <sha256 of the paged and the ragged kernels, per mask>)
function(vllm_flashinfer_batch_prefill module USE_SLIDING_WINDOW config_sha256)
  set(dir "${prefill_dir}/${module}")
  vllm_fill_in(flashinfer/batch_prefill_config.inc.in "${dir}/batch_prefill_config.inc")
  vllm_require_sha256("${dir}/batch_prefill_config.inc" "${config_sha256}" "reference's cache")
  configure_file("${prefill_patched}/csrc/batch_prefill.cu" "${dir}/batch_prefill.cu" COPYONLY)
  vllm_require_sha256("${dir}/batch_prefill.cu"
    6bd9fc14516c36e39079b170773ce8623c6a9993ba3a5a1304c0c2034afd8523 "reference's cache")
  configure_file("${VLLM_FLASHINFER_DATA}/csrc/batch_prefill_jit_binding.cu"
    "${dir}/batch_prefill_jit_binding.cu" COPYONLY)
  vllm_require_sha256("${dir}/batch_prefill_jit_binding.cu"
    fe6aab9226ae6ca4dc346e9d4b80bbd510ff10ad755edf5799841722ebd047a0 "reference's cache")
  configure_file("${VLLM_FLASHINFER_DATA}/csrc/batch_prefill_paged.cuh"
    "${dir}/batch_prefill_paged.cuh" COPYONLY)
  vllm_require_sha256("${dir}/batch_prefill_paged.cuh"
    70fef62609c646e81dc80ad30359435826d8e21f6dcf16d56c2523bcf713a7f4 "reference's cache")
  # The patched scheduler includes its neighbours by relative names.
  set(includes -isystem "${prefill_dir}/include"
    -isystem "${VLLM_FLASHINFER_DATA}/include/flashinfer/attention")
  set(objects "")
  set(kernel_sha256 ${ARGN})
  set(masks kNone kCausal kCustom kMultiItemScoring)
  foreach(index RANGE 0 3)
    list(GET masks ${index} MASK_MODE)
    foreach(kind paged ragged)
      set(name "batch_prefill_${kind}_kernel_mask_${index}")
      vllm_fill_in(flashinfer/batch_prefill_${kind}_kernel.cu.in "${dir}/${name}.cu")
      list(POP_FRONT kernel_sha256 expected_sha256)
      vllm_require_sha256("${dir}/${name}.cu" "${expected_sha256}" "reference's cache")
      vllm_flashinfer_object(object ${module} ${name} "${dir}/${name}.cu" ${includes})
      list(APPEND objects "${object}")
    endforeach()
  endforeach()
  foreach(name batch_prefill batch_prefill_jit_binding)
    vllm_flashinfer_object(object ${module} ${name} "${dir}/${name}.cu" ${includes})
    list(APPEND objects "${object}")
  endforeach()
  vllm_flashinfer_library(${module} ${objects})
endfunction()

vllm_flashinfer_batch_prefill(batch_prefill_fp8 false
  5821e6015a45df91509a1e70bbb2999792686100409e0f41a007bde1a30f141c
  8ab447f2357c1ffd08a5c20580db00aa53147e7cf50f0720b211ed64154336af
  9e2ad11353bf77d7b6d0dfb8ae9b2ac4239a0ff568c899a424b0d36d5ffcadbe
  b9be7544478c7699f4850d10cec8d85f89aeeb538b6bfd2a1d7e688db7aec12b
  c816c46819a1b3de335bffe4810d291689b32a7e54c5fe492053e6fdd124938f
  980da4d289d72024a14ae5ad57ef89bb493a08c08b22eb162afc7f50a4b02e75
  b852469d24c2cb3041088efe77348df8b524165f64a9867c02cee2948076d75e
  465ca163f7535c0edb6ca3069b4eb904423008c50051489d5703f1fa8e5a11a2
  0fad4df1f90ae9c2d833cd15a8675ea725f0f8efe2a646ac5b4ecd046fa5323a)
vllm_flashinfer_batch_prefill(batch_prefill_fp8_window true
  cd0db0fccbf1eb9f713e222c4b9f942b6c5aa914deefbdf2cbd68084c9e28605
  51fb329b5dea2b3516c3af5e7a402cb957627752efac6a4b6593aeae85c2cc6b
  51743b5397d7df47ae0e1b20bb687fadeb25aedede2a7190a0b06acdc4a5d4e2
  ded74470b0c382c181c937ac498410516a7f18283585c5f68bb1f2e91268b341
  752c053d6e43560160b71b20fa0c102d758b34c41c7f1bbe926cb05b55407637
  68c3caacfcc700bed91ab1ffb840071b8e4dddd3847a12d03233698cb51a4429
  b4ed5bf7364e1ebd072d0cb2448999e659a6aeb20c34f847f6d91cf6f8dfacfc
  7071968010b1b4c6c54d0c0312b41380a344c9a1372272b38b3fe6317006d685
  653046b38184e9cfafdcf552d93d6ec6a0a2528b57fdda239e6dc660596475c4)

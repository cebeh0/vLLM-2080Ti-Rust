// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).
//
// Builds libvllm_shim.so, libvllm_sm75_fork.so and the FlashInfer modules
// libflashinfer_{norm,sampling,topk,pcie_ipc_comm}.so with CMake against
// libtorch, tvm_ffi and FlashInfer of the reference image.
//
// VLLM_TORCH_DIR        torch package directory (default: path inside the
//                       reference image vllm-2080ti:0.3.5-post8-vllm0.34.0)
// VLLM_FORK_SOURCE_DIR  docker/sm75/qwen4 of the fork (default: relative to
//                       this crate inside the repository)

use std::env;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

const DEFAULT_TORCH_DIR: &str = "/usr/local/lib/python3.12/dist-packages/torch";

fn sha256_hex(path: &Path) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut file =
        File::open(path).unwrap_or_else(|e| panic!("cannot open {}: {e}", path.display()));
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let mut hex = String::with_capacity(64);
    for byte in hasher.finalize() {
        hex.push(char::from(HEX[usize::from(byte >> 4)]));
        hex.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    hex
}

fn main() {
    println!("cargo:rerun-if-env-changed=VLLM_TORCH_DIR");
    println!("cargo:rerun-if-env-changed=VLLM_FORK_SOURCE_DIR");
    println!("cargo:rerun-if-changed=cpp");

    let torch_dir =
        PathBuf::from(env::var("VLLM_TORCH_DIR").unwrap_or_else(|_| DEFAULT_TORCH_DIR.into()));
    let cmake_prefix = torch_dir.join("share").join("cmake");
    assert!(
        cmake_prefix
            .join("Torch")
            .join("TorchConfig.cmake")
            .is_file(),
        "TorchConfig.cmake not found below {}; set VLLM_TORCH_DIR to the torch package directory",
        cmake_prefix.display()
    );

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let fork_dir = env::var("VLLM_FORK_SOURCE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest_dir.join("../../../docker/sm75/qwen4"));
    let fork_dir = fork_dir.canonicalize().unwrap_or_else(|e| {
        panic!(
            "fork sources not found at {} ({e}); build inside the repository or set VLLM_FORK_SOURCE_DIR",
            fork_dir.display()
        )
    });
    for source in ["gdn_checkpoints.cu", "qsa_sm75_paged.cu"] {
        println!("cargo:rerun-if-changed={}", fork_dir.join(source).display());
    }

    let dst = cmake::Config::new("cpp")
        .define("CMAKE_PREFIX_PATH", &cmake_prefix)
        .define("VLLM_FORK_SOURCE_DIR", &fork_dir)
        .profile("Release")
        .build();
    let lib_dir = dst.join("lib");
    let torch_lib = torch_dir.join("lib");

    // The fork library is loaded at run time (vllm_sys::library), not linked.
    let fork_lib = lib_dir.join("libvllm_sm75_fork.so");
    println!(
        "cargo:rustc-env=VLLM_SM75_FORK_LIBRARY={}",
        fork_lib.display()
    );
    println!(
        "cargo:rustc-env=VLLM_SM75_FORK_SHA256={}",
        sha256_hex(&fork_lib)
    );

    // FlashInfer modules, loaded at run time through TVM-FFI (vllm_sys::flashinfer).
    for module in ["norm", "sampling", "topk", "pcie_ipc_comm"] {
        let lib = lib_dir.join(format!("libflashinfer_{module}.so"));
        let key = module.to_ascii_uppercase();
        println!(
            "cargo:rustc-env=VLLM_FLASHINFER_{key}_LIBRARY={}",
            lib.display()
        );
        println!(
            "cargo:rustc-env=VLLM_FLASHINFER_{key}_SHA256={}",
            sha256_hex(&lib)
        );
    }

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=vllm_shim");
    // Runtime search path for the test, bench and binary targets of this package.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", torch_lib.display());
    // Exported to dependents as DEP_VLLM_SHIM_LIBDIR / DEP_VLLM_SHIM_TORCH_LIBDIR.
    println!("cargo:libdir={}", lib_dir.display());
    println!("cargo:torch_libdir={}", torch_lib.display());
}

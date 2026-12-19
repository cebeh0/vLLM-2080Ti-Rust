// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).
//
// Builds libvllm_shim.so with CMake against libtorch of the reference image.
// VLLM_TORCH_DIR selects the torch package directory; the default is the
// path inside the reference image vllm-2080ti:0.3.5-post8-vllm0.34.0.

use std::env;
use std::path::PathBuf;

const DEFAULT_TORCH_DIR: &str = "/usr/local/lib/python3.12/dist-packages/torch";

fn main() {
    println!("cargo:rerun-if-env-changed=VLLM_TORCH_DIR");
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

    let dst = cmake::Config::new("cpp")
        .define("CMAKE_PREFIX_PATH", &cmake_prefix)
        .profile("Release")
        .build();
    let lib_dir = dst.join("lib");
    let torch_lib = torch_dir.join("lib");

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=vllm_shim");
    // Runtime search path for the test, bench and binary targets of this package.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", torch_lib.display());
    // Exported to dependents as DEP_VLLM_SHIM_LIBDIR / DEP_VLLM_SHIM_TORCH_LIBDIR.
    println!("cargo:libdir={}", lib_dir.display());
    println!("cargo:torch_libdir={}", torch_lib.display());
}

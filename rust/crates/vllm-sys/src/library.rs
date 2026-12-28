// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Loading of operator libraries into the libtorch dispatcher.
//!
//! Only libraries whose SHA-256 matches a known binary are loaded: loading
//! runs the library's static initializers, which for the libraries below only
//! register operators. The images are read-only, so the file cannot change
//! between hashing and loading.
//!
//! In the build tree the libraries lie where the reference image and this
//! crate's build have them. The port's own image has all of them in one
//! directory and names it in [`LIBRARIES_VARIABLE`]; the SHA-256 are the same.

use std::env;
use std::ffi::{CString, OsString};
use std::fs::File;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::{check, Error, Result};
use crate::ffi;

/// `site-packages` directory of the reference image.
pub const DEFAULT_SITE_PACKAGES: &str = "/usr/local/lib/python3.12/dist-packages";

/// Environment variable with the directory of all kernel libraries: those of
/// the reference image below it as below `site-packages`, those that this
/// crate builds directly in it.
pub const LIBRARIES_VARIABLE: &str = "RUSTPORT_LIBRARIES";

/// Prebuilt kernel library of the reference image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReferenceLibrary {
    /// Path below `site-packages`.
    pub relative_path: &'static str,
    /// SHA-256 in the image `vllm-2080ti:0.3.5-post8-vllm0.34.0`.
    pub sha256: &'static str,
}

/// vLLM `_C` (incl. `_C_cache_ops`, `_C_custom_ar`), vLLM `_moe_C` and the
/// Humming launcher, as loaded by the reference (decision in
/// `docs/rust-port/PHASE-PLAN.md`, Phase 1).
pub const REFERENCE_LIBRARIES: [ReferenceLibrary; 3] = [
    ReferenceLibrary {
        relative_path: "vllm/_C_stable_libtorch.abi3.so",
        sha256: "8d7cc7c9878ef4ec34969e64cab50f34e34bd18ee4633ff8b228127581f84612",
    },
    ReferenceLibrary {
        relative_path: "vllm/_moe_C_stable_libtorch.abi3.so",
        sha256: "7fd13f505ffae06035bbdc17f79f7b82582c4e712eff87f274ff262540696d4e",
    },
    ReferenceLibrary {
        relative_path: "humming/_native/x86_64/libhumming_launcher.so",
        sha256: "e9dd1cdc61649b4b4962a92c5ca8dcc8e1195b44167a39b417d4d7808fafcd7c",
    },
];

/// Fork extensions of the image without Python symbols (`TORCH_LIBRARY`, no
/// pybind11): QSA-WMMA and DCP-direct (`qwen4_sm75::`, DCP2 path) and the
/// SM75 NVFP4 Marlin GEMM (`_sm75_marlin::`). Loaded from the image like vLLM
/// `_C`.
pub const FORK_IMAGE_LIBRARIES: [ReferenceLibrary; 3] = [
    ReferenceLibrary {
        relative_path: "vllm/models/qwen4_exp/nvidia/qwen4_sm75_qsa_wmma.so",
        sha256: "db44622379c29451fa8053ff3a56d7f68ca3724e07b0396ec57b588333520a63",
    },
    ReferenceLibrary {
        relative_path: "vllm/models/qwen4_exp/nvidia/qwen4_sm75_dcp_direct_fp32.so",
        sha256: "9d97485a1f056ac662288bd97ed29dc308afacde21e797ad76cc0bb2f7d4e379",
    },
    ReferenceLibrary {
        relative_path: "_vllm_sm75_nvfp4_marlin.so",
        sha256: "f7159b361adfd30ee9c03f125aac385906e62e92461df9ba0a6df787076058d4",
    },
];

/// Fork extensions that the image ships as pybind11 modules, for comparison
/// with [`SM75_FORK_LIBRARY`] and [`SM75_FLASHQLA_LIBRARY`] (same kernels,
/// built without the pybind11 block).
pub const FORK_PYBIND_LIBRARIES: [ReferenceLibrary; 3] = [
    ReferenceLibrary {
        relative_path: "qwen4_sm75_gdn.so",
        sha256: "b5c3bf1d5da0e201e5ef77dcd269d47c4d4dd109d733a794974a5b425a3bb3ad",
    },
    ReferenceLibrary {
        relative_path: "vllm/models/qwen4_exp/nvidia/ops/qwen4_sm75_qsa_paged.so",
        sha256: "9b616dc6f5a0c9799a44173a24c5fd3cda85f54fbbbb065fe611ed0ac6864ae7",
    },
    ReferenceLibrary {
        relative_path: "flash_qla_legacy_gdn.so",
        sha256: "33cfeb89f0d0d32f7fcdf2b7f077e087174e21096cff5d8894bc07b61068faa1",
    },
];

/// `libvllm_sm75_fork.so` as built by this crate: the fork's GDN and QSA-paged
/// extensions without their pybind11 block, operators in `sm75_fork::`.
pub const SM75_FORK_LIBRARY: &str = env!("VLLM_SM75_FORK_LIBRARY");
/// SHA-256 of [`SM75_FORK_LIBRARY`], taken when it was built.
pub const SM75_FORK_SHA256: &str = env!("VLLM_SM75_FORK_SHA256");

/// `libvllm_sm75_flashqla.so` as built by this crate: the fork's legacy
/// FlashQLA GDN extension (`flash_qla_legacy_gdn`, GDN prefill of the parity
/// reference) without its pybind11 block, operators in `sm75_flashqla::`.
pub const SM75_FLASHQLA_LIBRARY: &str = env!("VLLM_SM75_FLASHQLA_LIBRARY");
/// SHA-256 of [`SM75_FLASHQLA_LIBRARY`], taken when it was built.
pub const SM75_FLASHQLA_SHA256: &str = env!("VLLM_SM75_FLASHQLA_SHA256");

/// `libvllm_sm75_muse.so` as built by this crate: the packed embedding and
/// the norm that the fork (v0.3.8) has for Muse Glimmer, operators in
/// `sm75_muse::`.
pub const SM75_MUSE_LIBRARY: &str = env!("VLLM_SM75_MUSE_LIBRARY");
/// SHA-256 of [`SM75_MUSE_LIBRARY`], taken when it was built.
pub const SM75_MUSE_SHA256: &str = env!("VLLM_SM75_MUSE_SHA256");

/// [`LIBRARIES_VARIABLE`]; set to nothing it counts as not set.
fn library_dir() -> Option<OsString> {
    env::var_os(LIBRARIES_VARIABLE).filter(|dir| !dir.is_empty())
}

/// Where the libraries of the reference image are in this environment, for
/// [`load_reference_libraries`].
pub fn reference_dir() -> PathBuf {
    library_dir().map_or_else(|| DEFAULT_SITE_PACKAGES.into(), PathBuf::from)
}

/// Where a library that this crate built at `built` is in this environment.
pub(crate) fn built_library(built: &str) -> PathBuf {
    located(built, library_dir())
}

fn located(built: &str, dir: Option<OsString>) -> PathBuf {
    let built = Path::new(built);
    match (dir, built.file_name()) {
        (Some(dir), Some(name)) => Path::new(&dir).join(name),
        _ => built.to_owned(),
    }
}

/// Lower-case hex SHA-256 of a file.
pub fn sha256_file(path: &Path) -> Result<String> {
    let io_error = |e: io::Error| Error::new(format!("{}: {e}", path.display()));
    let mut file = File::open(path).map_err(io_error)?;
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher).map_err(io_error)?;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hex = String::with_capacity(64);
    for byte in hasher.finalize() {
        hex.push(char::from(HEX[usize::from(byte >> 4)]));
        hex.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    Ok(hex)
}

/// Loads `path` after checking its SHA-256 against `expected_sha256`.
/// The library stays loaded for the life of the process.
pub fn load_verified(path: &Path, expected_sha256: &str) -> Result<()> {
    let actual = sha256_file(path)?;
    if actual != expected_sha256 {
        return Err(Error::new(format!(
            "{}: SHA-256 {actual} differs from the expected {expected_sha256}",
            path.display()
        )));
    }
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| Error::new("library path contains a NUL byte"))?;
    // SAFETY: c_path is NUL-terminated and outlives the call. The file's hash
    // matches a known binary whose static initializers only register
    // operators in the dispatcher.
    check(unsafe { ffi::vs_load_library(c_path.as_ptr()) })
}

fn load_all(site_packages: &Path, libraries: &[ReferenceLibrary]) -> Result<Vec<PathBuf>> {
    libraries
        .iter()
        .map(|lib| {
            let path = site_packages.join(lib.relative_path);
            load_verified(&path, lib.sha256).map(|()| path)
        })
        .collect()
}

/// Loads all [`REFERENCE_LIBRARIES`] from `site_packages`. Returns the paths.
pub fn load_reference_libraries(site_packages: &Path) -> Result<Vec<PathBuf>> {
    load_all(site_packages, &REFERENCE_LIBRARIES)
}

/// Loads all [`FORK_IMAGE_LIBRARIES`] from `site_packages`. Returns the paths.
pub fn load_fork_image_libraries(site_packages: &Path) -> Result<Vec<PathBuf>> {
    load_all(site_packages, &FORK_IMAGE_LIBRARIES)
}

/// Loads [`SM75_FORK_LIBRARY`], or the copy of it in [`LIBRARIES_VARIABLE`],
/// after checking [`SM75_FORK_SHA256`].
pub fn load_sm75_fork() -> Result<PathBuf> {
    let path = built_library(SM75_FORK_LIBRARY);
    load_verified(&path, SM75_FORK_SHA256).map(|()| path)
}

/// Loads [`SM75_FLASHQLA_LIBRARY`], or the copy of it in
/// [`LIBRARIES_VARIABLE`], after checking [`SM75_FLASHQLA_SHA256`].
pub fn load_sm75_flashqla() -> Result<PathBuf> {
    let path = built_library(SM75_FLASHQLA_LIBRARY);
    load_verified(&path, SM75_FLASHQLA_SHA256).map(|()| path)
}

/// Loads [`SM75_MUSE_LIBRARY`], or the copy of it in [`LIBRARIES_VARIABLE`],
/// after checking [`SM75_MUSE_SHA256`].
pub fn load_sm75_muse() -> Result<PathBuf> {
    let path = built_library(SM75_MUSE_LIBRARY);
    load_verified(&path, SM75_MUSE_SHA256).map(|()| path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directory_replaces_the_one_of_the_build() {
        let built = "/build/out/lib/libvllm_sm75_fork.so";
        assert_eq!(located(built, None), Path::new(built));
        assert_eq!(
            located(built, Some("/opt/lib".into())),
            Path::new("/opt/lib/libvllm_sm75_fork.so")
        );
    }

    #[test]
    fn another_file_is_not_loaded() {
        let file = env::temp_dir().join(format!("vllm-sys-library-{}.so", std::process::id()));
        std::fs::write(&file, "not the library").unwrap();
        let error = load_verified(&file, SM75_FORK_SHA256).unwrap_err();
        std::fs::remove_file(&file).unwrap();
        assert!(error.to_string().contains("differs from the expected"));
    }
}

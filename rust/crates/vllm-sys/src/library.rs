// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Loading of operator libraries into the libtorch dispatcher.
//!
//! Only libraries whose SHA-256 matches a known binary are loaded: loading
//! runs the library's static initializers, which for the libraries below only
//! register operators. The reference image is read-only, so the file cannot
//! change between hashing and loading.

use std::ffi::CString;
use std::fs::File;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::{check, Error, Result};
use crate::ffi;

/// `site-packages` directory of the reference image.
pub const DEFAULT_SITE_PACKAGES: &str = "/usr/local/lib/python3.12/dist-packages";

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
/// `docs/rust-port/PHASENPLAN.md`, Phase 1).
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

/// Loads all [`REFERENCE_LIBRARIES`] from `site_packages`. Returns the paths.
pub fn load_reference_libraries(site_packages: &Path) -> Result<Vec<PathBuf>> {
    REFERENCE_LIBRARIES
        .iter()
        .map(|lib| {
            let path = site_packages.join(lib.relative_path);
            load_verified(&path, lib.sha256).map(|()| path)
        })
        .collect()
}

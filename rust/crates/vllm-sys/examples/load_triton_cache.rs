// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Loads every kernel of a Triton cache directory (`<hash>/<name>.json` plus
//! `<name>.cubin`) with `vllm_sys::triton` on GPU 0 and, where the entry still
//! has `<name>.ptx`, checks the parameter count against its `.param` list
//! (kernels-aot keeps only cubin and metadata). Prints one TSV row per kernel
//! and exits with status 1 if any kernel fails.
//!
//! Usage: load_triton_cache <triton-cache-dir>

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use vllm_sys::triton::{TritonKernel, TritonMetadata};

fn check(entry: &Path, json: &Path) -> Result<String, String> {
    let text = fs::read_to_string(json).map_err(|e| e.to_string())?;
    let meta = TritonMetadata::from_json(&text).map_err(|e| e.to_string())?;
    let cubin = fs::read(entry.join(format!("{}.cubin", meta.name))).map_err(|e| e.to_string())?;
    let ptx = fs::read_to_string(entry.join(format!("{}.ptx", meta.name))).ok();
    let name = meta.name.clone();
    let (warps, shared) = (meta.num_warps, meta.shared);
    let kernel = TritonKernel::load(0, &cubin, meta).map_err(|e| e.to_string())?;
    let sizes = kernel.function().param_sizes().map_err(|e| e.to_string())?;
    let attrs = kernel.function().attributes().map_err(|e| e.to_string())?;
    if let Some(ptx) = ptx {
        let ptx_params = ptx.matches(".param ").count();
        if ptx_params != sizes.len() {
            return Err(format!(
                "{name}: {} parameters in the cubin, {ptx_params} in the PTX",
                sizes.len()
            ));
        }
    }
    if attrs.max_threads_per_block < 32 * warps as i32 {
        return Err(format!(
            "{name}: needs {} threads, the cubin allows {}",
            32 * warps,
            attrs.max_threads_per_block
        ));
    }
    Ok(format!(
        "{name}\t{}\t{warps}\t{shared}\t{}\t{}\t{}",
        sizes.len(),
        attrs.num_regs,
        attrs.local_size_bytes / 4,
        attrs.binary_version
    ))
}

fn main() -> ExitCode {
    let Some(dir) = std::env::args().nth(1) else {
        eprintln!("usage: load_triton_cache <triton-cache-dir>");
        return ExitCode::from(2);
    };
    let mut entries: Vec<_> = match fs::read_dir(&dir) {
        Ok(read) => read.filter_map(|e| e.ok().map(|e| e.path())).collect(),
        Err(e) => {
            eprintln!("{dir}: {e}");
            return ExitCode::from(2);
        }
    };
    entries.sort();
    println!("kernel\tparams\tnum_warps\tshared\tregs\tspills\tsm");
    let (mut ok, mut failed) = (0usize, 0usize);
    for entry in &entries {
        let Ok(files) = fs::read_dir(entry) else {
            continue;
        };
        for json in files.filter_map(|f| f.ok().map(|f| f.path())) {
            let file = json
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if !file.ends_with(".json") || file.starts_with("__grp__") {
                continue;
            }
            match check(entry, &json) {
                Ok(row) => {
                    ok += 1;
                    println!("{row}");
                }
                Err(e) => {
                    failed += 1;
                    eprintln!("FAILED {}: {e}", json.display());
                }
            }
        }
    }
    eprintln!("{ok} kernels loaded, {failed} failed");
    if failed == 0 && ok > 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Loads every Humming kernel that `kernels-aot/humming/build.py` produced
//! (`<hash>/kernel.cubin` plus `runtime.json`) on GPU 0 and resolves each
//! runtime object's function the way Humming's `KernelRuntime.load_cubin`
//! does: the one kernel entry point whose name contains the object's name.
//! Prints one TSV row per kernel object and exits with status 1 if any fails.
//!
//! Usage: load_humming_kernels <humming-aot-dir>

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use serde_json::Value as Json;
use vllm_sys::cubin::{self, CubinModule};

fn check(dir: &Path) -> Result<Vec<String>, String> {
    let bytes = fs::read(dir.join("kernel.cubin")).map_err(|e| e.to_string())?;
    let runtime: Json = serde_json::from_str(
        &fs::read_to_string(dir.join("runtime.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let objects = runtime
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or("runtime.json lists no kernel object")?;
    let names = cubin::kernel_names(&bytes).map_err(|e| e.to_string())?;
    let module = CubinModule::load(0, &bytes).map_err(|e| e.to_string())?;
    let hash = dir.file_name().unwrap_or_default().to_string_lossy();
    let mut rows = Vec::new();
    for object in objects {
        let name = object["name"]
            .as_str()
            .ok_or("runtime object without a name")?;
        let matched: Vec<&String> = names.iter().filter(|n| n.contains(name)).collect();
        let [symbol] = matched.as_slice() else {
            return Err(format!(
                "{name}: {} matching kernels in {names:?}",
                matched.len()
            ));
        };
        let function = module.function(symbol).map_err(|e| e.to_string())?;
        let attrs = function.attributes().map_err(|e| e.to_string())?;
        let params = function.param_sizes().map_err(|e| e.to_string())?;
        rows.push(format!(
            "{hash}\t{}\t{name}\t{}\t{}\t{}\t{}\t{}",
            object["class"].as_str().unwrap_or("?"),
            params.len(),
            attrs.num_regs,
            attrs.shared_size_bytes,
            attrs.local_size_bytes,
            attrs.max_threads_per_block
        ));
    }
    Ok(rows)
}

fn main() -> ExitCode {
    let Some(dir) = std::env::args().nth(1) else {
        eprintln!("usage: load_humming_kernels <humming-aot-dir>");
        return ExitCode::from(2);
    };
    let mut entries: Vec<_> = match fs::read_dir(&dir) {
        Ok(read) => read
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("kernel.cubin").is_file())
            .collect(),
        Err(e) => {
            eprintln!("{dir}: {e}");
            return ExitCode::from(2);
        }
    };
    entries.sort();
    println!("hash\tclass\tname\tparams\tregs\tshared\tlocal\tmax_threads");
    let (mut ok, mut failed) = (0usize, 0usize);
    for entry in &entries {
        match check(entry) {
            Ok(rows) => {
                ok += rows.len();
                for row in rows {
                    println!("{row}");
                }
            }
            Err(e) => {
                failed += 1;
                eprintln!("FAILED {}: {e}", entry.display());
            }
        }
    }
    eprintln!(
        "{} cubins, {ok} kernel objects resolved, {failed} cubins failed",
        entries.len()
    );
    if failed == 0 && ok > 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

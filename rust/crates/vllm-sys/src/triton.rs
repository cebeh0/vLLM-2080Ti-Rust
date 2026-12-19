// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Precompiled Triton 3.8 kernels, launched with the convention of
//! `triton/backends/nvidia/driver.{py,c}` of the reference image:
//!
//! - load: `cuModuleLoadData`, `cuModuleGetFunction`, then the shared-memory
//!   setup of `loadBinary` for `metadata.shared`;
//! - launch on the current stream of the kernel's device
//!   (`JITFunction.run` passes `get_current_stream`), skipped for an empty
//!   grid; grid `(x * num_ctas, y, z)`, block `32 * num_warps`, dynamic
//!   shared memory `metadata.shared`;
//! - parameters: the non-constexpr kernel arguments, then the global and
//!   profile scratch pointers (null when their size is 0).

use serde_json::Value as Json;

use crate::cubin::{CubinFunction, CubinModule, KernelArg, LaunchConfig};
use crate::error::{Error, Result};
use crate::stream::Stream;
use crate::tensor::{DType, Device, Tensor};

/// Architecture of the reference route (2080 Ti).
const SM75: i64 = 75;

/// The fields of a Triton cache entry `<name>.json` that the launch needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TritonMetadata {
    pub name: String,
    pub hash: String,
    pub triton_version: String,
    pub arch: i64,
    pub num_warps: u32,
    pub num_ctas: u32,
    /// Dynamic shared memory in bytes.
    pub shared: u32,
    pub global_scratch_size: u64,
    pub global_scratch_align: u64,
    pub profile_scratch_size: u64,
    pub profile_scratch_align: u64,
    pub launch_cooperative_grid: bool,
    pub launch_pdl: bool,
}

fn field<'a>(json: &'a Json, key: &str) -> Result<&'a Json> {
    json.get(key)
        .ok_or_else(|| Error::new(format!("Triton metadata has no field {key}")))
}

fn str_field(json: &Json, key: &str) -> Result<String> {
    field(json, key)?
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| Error::new(format!("Triton metadata field {key} is not a string")))
}

fn u64_field(json: &Json, key: &str) -> Result<u64> {
    field(json, key)?.as_u64().ok_or_else(|| {
        Error::new(format!(
            "Triton metadata field {key} is not an unsigned integer"
        ))
    })
}

fn u32_field(json: &Json, key: &str) -> Result<u32> {
    let v = u64_field(json, key)?;
    u32::try_from(v)
        .map_err(|_| Error::new(format!("Triton metadata field {key} = {v} out of range")))
}

fn bool_field(json: &Json, key: &str) -> Result<bool> {
    field(json, key)?
        .as_bool()
        .ok_or_else(|| Error::new(format!("Triton metadata field {key} is not a bool")))
}

impl TritonMetadata {
    /// Parses the metadata file Triton writes next to the cubin.
    pub fn from_json(text: &str) -> Result<Self> {
        let json: Json = serde_json::from_str(text)
            .map_err(|e| Error::new(format!("Triton metadata is not valid JSON: {e}")))?;
        let target = field(&json, "target")?;
        Ok(Self {
            name: str_field(&json, "name")?,
            hash: str_field(&json, "hash")?,
            triton_version: str_field(&json, "triton_version")?,
            arch: field(target, "arch")?
                .as_i64()
                .ok_or_else(|| Error::new("Triton metadata target.arch is not an integer"))?,
            num_warps: u32_field(&json, "num_warps")?,
            num_ctas: u32_field(&json, "num_ctas")?,
            shared: u32_field(&json, "shared")?,
            global_scratch_size: u64_field(&json, "global_scratch_size")?,
            global_scratch_align: u64_field(&json, "global_scratch_align")?,
            profile_scratch_size: u64_field(&json, "profile_scratch_size")?,
            profile_scratch_align: u64_field(&json, "profile_scratch_align")?,
            launch_cooperative_grid: bool_field(&json, "launch_cooperative_grid")?,
            launch_pdl: bool_field(&json, "launch_pdl")?,
        })
    }
}

/// A Triton kernel loaded from its cubin and metadata.
#[derive(Debug)]
pub struct TritonKernel {
    function: CubinFunction,
    metadata: TritonMetadata,
}

impl TritonKernel {
    /// Loads `cubin` on `device`. Refuses metadata this launcher cannot
    /// follow on SM75: thread-block clusters (`num_ctas > 1`, sm_90+), PDL
    /// (sm_90+) and profiling scratch (Proton instrumentation). None of the
    /// 178 kernel variants in the reference's Triton cache uses them.
    pub fn load(device: i32, cubin: &[u8], metadata: TritonMetadata) -> Result<Self> {
        let refuse = |what: String| {
            Err(Error::new(format!(
                "Triton kernel {}: {what}",
                metadata.name
            )))
        };
        if metadata.arch != SM75 {
            return refuse(format!("compiled for sm_{}, not sm_75", metadata.arch));
        }
        if metadata.num_ctas != 1 {
            return refuse(format!(
                "num_ctas = {} needs thread-block clusters (sm_90+)",
                metadata.num_ctas
            ));
        }
        if metadata.launch_pdl {
            return refuse("launch_pdl needs programmatic dependent launch (sm_90+)".to_owned());
        }
        if metadata.profile_scratch_size != 0 {
            return refuse("profile scratch (Proton instrumentation) is not supported".to_owned());
        }
        if metadata.num_warps == 0 || metadata.num_warps > 32 {
            return refuse(format!("num_warps = {} out of range", metadata.num_warps));
        }
        let module = CubinModule::load(device, cubin)?;
        let function = module.function(&metadata.name)?;
        let attributes = function.attributes()?;
        if i64::from(attributes.binary_version) != SM75 {
            return refuse(format!(
                "cubin holds sm_{} code, not sm_75",
                attributes.binary_version
            ));
        }
        function.prepare_shared_triton(metadata.shared)?;
        Ok(Self { function, metadata })
    }

    pub fn metadata(&self) -> &TritonMetadata {
        &self.metadata
    }

    pub fn function(&self) -> &CubinFunction {
        &self.function
    }

    /// Launches on the current stream of the kernel's device. `args` are the
    /// non-constexpr kernel arguments in signature order; the scratch
    /// pointers are appended here.
    pub fn launch(&self, grid: [u32; 3], args: &[KernelArg<'_>]) -> Result<()> {
        let blocks = u64::from(grid[0]) * u64::from(grid[1]) * u64::from(grid[2]);
        if blocks == 0 {
            return Ok(());
        }
        let meta = &self.metadata;
        let device = self.function.device();
        // Triton allocates grid * num_ctas * size bytes through the allocator
        // set with triton.set_allocator; vLLM's set_triton_allocator uses
        // torch.empty(size, dtype=int8) on the device. The caching allocator
        // orders the reuse of the block on the current stream after the launch.
        let scratch = if meta.global_scratch_size > 0 {
            let bytes = blocks * u64::from(meta.num_ctas) * meta.global_scratch_size;
            let bytes =
                i64::try_from(bytes).map_err(|_| Error::new("global scratch size out of range"))?;
            Some(Tensor::empty(&[bytes], DType::I8, Device::Cuda(device))?)
        } else {
            None
        };
        let mut full: Vec<KernelArg<'_>> = Vec::with_capacity(args.len() + 2);
        full.extend_from_slice(args);
        full.push(
            scratch
                .as_ref()
                .map_or(KernelArg::NullPtr, KernelArg::Tensor),
        );
        full.push(KernelArg::NullPtr);
        let config = LaunchConfig {
            grid: [
                grid[0]
                    .checked_mul(meta.num_ctas)
                    .ok_or_else(|| Error::new("grid x * num_ctas overflows"))?,
                grid[1],
                grid[2],
            ],
            block: [32 * meta.num_warps, 1, 1],
            shared_bytes: meta.shared,
            stream: Stream::current(device)?,
            cooperative: meta.launch_cooperative_grid,
            programmatic_serialization: meta.launch_pdl,
        };
        self.function.launch(&config, &full)
    }
}

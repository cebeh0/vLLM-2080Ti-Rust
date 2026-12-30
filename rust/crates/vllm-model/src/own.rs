// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The GPU kernels of this port (`rust/kernels`, Phase 9): their cubins and
//! how they are launched. [`NewKernels`](crate::NewKernels) says which of them
//! take the place of the original's.

use std::collections::HashMap;
use std::path::Path;

use vllm_sys::cubin::{kernel_names, CubinFunction, CubinModule, KernelArg, LaunchConfig};
use vllm_sys::{DType, Error, Result, Stream, Tensor};

/// The most rows a kernel for decode steps takes: four requests with seven
/// drafts each. Those of Muse Glimmer take fewer.
pub const MAX_ROWS: i64 = 32;
/// Threads of a warp.
pub(crate) const WARP: u32 = 32;

/// The kernels of one cubin on one device, by name.
#[derive(Debug)]
pub struct OwnKernels {
    device: i32,
    kernels: HashMap<String, CubinFunction>,
}

impl OwnKernels {
    /// Loads `<dir>/<name>.cubin` as `kernels/build.sh` writes it.
    pub fn load(device: i32, dir: &Path, name: &str) -> Result<Self> {
        let path = dir.join(format!("{name}.cubin"));
        let cubin = std::fs::read(&path).map_err(|e| {
            Error::new(format!(
                "{}: {e}; rust/kernels/build.sh builds the new kernels",
                path.display()
            ))
        })?;
        let module = CubinModule::load(device, &cubin)?;
        let kernels = (kernel_names(&cubin)?.into_iter())
            .map(|name| Ok((name.clone(), module.function(&name)?)))
            .collect::<Result<_>>()?;
        Ok(Self { device, kernels })
    }

    /// Launches `<kernel>_<tiles>x<warps>` for `rows` rows, 8 per tile, with
    /// `blocks` thread blocks of `warps` warps on the current stream.
    pub(crate) fn launch(
        &self,
        kernel: &str,
        rows: i64,
        warps: u32,
        blocks: i64,
        args: &[KernelArg<'_>],
    ) -> Result<()> {
        if !(1..=MAX_ROWS).contains(&rows) {
            return Err(Error::new(format!("{kernel}: {rows} rows")));
        }
        self.start(&format!("{kernel}_{}", (rows + 7) / 8), warps, blocks, args)
    }

    /// Launches `<kernel>x<warps>` with `blocks` thread blocks of `warps`
    /// warps on the current stream.
    pub(crate) fn start(
        &self,
        kernel: &str,
        warps: u32,
        blocks: i64,
        args: &[KernelArg<'_>],
    ) -> Result<()> {
        let name = format!("{kernel}x{warps}");
        let function = (self.kernels.get(&name))
            .ok_or_else(|| Error::new(format!("the new kernels have no {name}")))?;
        let blocks = u32::try_from(blocks)
            .map_err(|_| Error::new(format!("{name}: {blocks} thread blocks")))?;
        let config = LaunchConfig {
            grid: [blocks, 1, 1],
            block: [WARP * warps, 1, 1],
            shared_bytes: 0,
            stream: Stream::current(self.device)?,
            cooperative: false,
            programmatic_serialization: false,
        };
        function.launch(&config, args)
    }
}

/// A size or count as the kernels take it.
pub(crate) fn int(n: i64) -> Result<KernelArg<'static>> {
    i32::try_from(n)
        .map(KernelArg::I32)
        .map_err(|_| Error::new(format!("kernel argument {n} out of range")))
}

/// A tensor the kernel can do without.
pub(crate) fn optional(t: Option<&Tensor>) -> KernelArg<'_> {
    t.map_or(KernelArg::NullPtr, KernelArg::Tensor)
}

/// Whether the kernels can read `t` as FP16 values `sizes`: without gaps, and
/// in loads of 16 bytes.
pub(crate) fn is_plain(t: &Tensor, sizes: &[i64]) -> Result<bool> {
    Ok(t.dtype()? == DType::F16
        && t.sizes()? == sizes
        && t.is_contiguous()?
        && t.data_ptr()? % 16 == 0)
}

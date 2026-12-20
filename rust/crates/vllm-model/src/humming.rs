// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The precompiled Humming kernels of the route (`rust/kernels-aot`, output
//! `humming/<key>/{kernel.cubin,runtime.json}`) and the launches the model
//! makes itself. Humming compiles these kernels at run time (NVRTC); the port
//! loads the cubins the kernels-aot build produced from the same sources and
//! checked against the reference's own builds.

use std::path::{Path, PathBuf};

use serde_json::Value;
use vllm_sys::cubin::{kernel_names, CubinFunction, CubinModule, KernelArg, LaunchConfig};
use vllm_sys::{DType, Error, Result, Stream, Tensor};

use crate::ops;

/// One kernel of the kernels-aot Humming output: a `KernelRuntime` subclass
/// with its template expression.
#[derive(Debug, Clone)]
pub struct HummingKernel {
    /// The directory holding `kernel.cubin`.
    pub dir: PathBuf,
    /// The Python class of the kernel runtime, e.g.
    /// `humming.kernel.repack_weight.RepackWeightKernel`.
    pub class: String,
    /// `KernelRuntime.name`: the substring by which `load_cubin` picks the
    /// kernel among the cubin's entry points.
    pub name: String,
    /// The template expression the cubin instantiates.
    pub kernel_expr: String,
}

impl HummingKernel {
    pub fn cubin_path(&self) -> PathBuf {
        self.dir.join("kernel.cubin")
    }
}

/// The Humming kernels of a kernels-aot output directory.
#[derive(Debug, Clone)]
pub struct HummingKernels {
    kernels: Vec<HummingKernel>,
}

/// A template expression without whitespace (the build writes it over
/// several lines).
fn compact(expr: &str) -> String {
    expr.chars().filter(|c| !c.is_whitespace()).collect()
}

impl HummingKernels {
    /// Reads every `<dir>/<key>/runtime.json`.
    pub fn open(dir: &Path) -> Result<Self> {
        let entries =
            std::fs::read_dir(dir).map_err(|e| Error::new(format!("{}: {e}", dir.display())))?;
        let mut kernels = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| Error::new(format!("{}: {e}", dir.display())))?;
            let path = entry.path().join("runtime.json");
            if !path.is_file() {
                continue;
            }
            let text = std::fs::read_to_string(&path)
                .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
            let json: Value = serde_json::from_str(&text)
                .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
            let records = json
                .as_array()
                .ok_or_else(|| Error::new(format!("{}: not a list", path.display())))?;
            for record in records {
                let field = |key: &str| -> Result<String> {
                    record[key].as_str().map(str::to_owned).ok_or_else(|| {
                        Error::new(format!("{}: record without {key}", path.display()))
                    })
                };
                kernels.push(HummingKernel {
                    dir: entry.path(),
                    class: field("class")?,
                    name: field("name")?,
                    kernel_expr: field("kernel_expr")?,
                });
            }
        }
        Ok(Self { kernels })
    }

    pub fn kernels(&self) -> &[HummingKernel] {
        &self.kernels
    }

    /// The one kernel of `class` instantiating `kernel_expr` (compared
    /// without whitespace).
    pub fn find(&self, class: &str, kernel_expr: &str) -> Result<&HummingKernel> {
        let expr = compact(kernel_expr);
        let mut found = self
            .kernels
            .iter()
            .filter(|k| k.class == class && compact(&k.kernel_expr) == expr);
        match (found.next(), found.next()) {
            (Some(k), None) => Ok(k),
            (None, _) => Err(Error::new(format!(
                "no Humming kernel {class} {kernel_expr} in the kernels-aot output"
            ))),
            (Some(a), Some(b)) => Err(Error::new(format!(
                "Humming kernel {class} {kernel_expr} built twice ({} and {})",
                a.dir.display(),
                b.dir.display()
            ))),
        }
    }

    /// Loads `kernel` on `device` and picks its entry point as
    /// `KernelRuntime.load_cubin` does: the one kernel name containing
    /// `kernel.name`.
    pub fn load(&self, kernel: &HummingKernel, device: i32) -> Result<CubinFunction> {
        let path = kernel.cubin_path();
        let cubin =
            std::fs::read(&path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let names = kernel_names(&cubin)?;
        let mut matched = names.iter().filter(|n| n.contains(&kernel.name));
        let symbol = match (matched.next(), matched.next()) {
            (Some(s), None) => s.clone(),
            _ => {
                return Err(Error::new(format!(
                    "{}: kernels {names:?}, expected exactly one containing {}",
                    path.display(),
                    kernel.name
                )))
            }
        };
        CubinModule::load(device, &cubin)?.function(&symbol)
    }
}

/// `RepackWeightKernel` for packed FP4 weights with FP16 activations
/// (`humming::repack_weight` as `transform_humming_weight` calls it for the
/// NVFP4 experts: weight_bits 4, activation_bits 16, packed, no int-to-fp
/// preprocessing, no zero point, interleave_mode 3).
#[derive(Debug)]
pub struct Fp4WeightRepack {
    function: CubinFunction,
}

const REPACK_CLASS: &str = "humming.kernel.repack_weight.RepackWeightKernel";
/// `weight_repack_nk<weight_bits, activation_bits, is_weight_packed,
/// should_preprocess_for_int2fp, should_preprocess_with_zp,
/// should_transpose_mini_block, group_size_zp, use_packed_k_layout,
/// use_native_dequant>`.
const REPACK_FP4_EXPR: &str = "weight_repack_nk<4, 16, 1, 0, 0, 0, 0, 0, 0>";
const WEIGHT_BITS: i64 = 4;
const ACTIVATION_BITS: i64 = 16;
/// `transform_humming_tensors`: mode 2 only for fused-e8m0 scales with FP8
/// activations.
const INTERLEAVE_MODE: u32 = 3;

impl Fp4WeightRepack {
    pub fn load(kernels: &HummingKernels, device: i32) -> Result<Self> {
        let kernel = kernels.find(REPACK_CLASS, REPACK_FP4_EXPR)?;
        Ok(Self {
            function: kernels.load(kernel, device)?,
        })
    }

    /// Repacks `inputs`, int32 `[E, N, K / 8]` (eight FP4 codes per word,
    /// row-major as stored), into the Humming layout int32
    /// `[E, K / 16, 2 * N]` on the current stream of its device.
    pub fn repack(&self, inputs: &Tensor) -> Result<Tensor> {
        let sizes = inputs.sizes()?;
        if sizes.len() != 3 || inputs.dtype()? != DType::I32 || !inputs.is_contiguous()? {
            return Err(Error::new(format!(
                "repack input must be contiguous int32 [E, N, K/8], got {sizes:?} {:?}",
                inputs.dtype()?
            )));
        }
        let (experts, shape_n) = (sizes[0], sizes[1]);
        let shape_k = sizes[2] * 32 / WEIGHT_BITS;
        // pack_size_k = 256 // activation_bits.
        let pack_size_k = 256 / ACTIVATION_BITS;
        if shape_k % pack_size_k != 0 {
            return Err(Error::new(format!(
                "K = {shape_k} not a multiple of {pack_size_k}"
            )));
        }
        let out = ops::new_empty(
            inputs,
            &[
                experts,
                shape_k / pack_size_k,
                shape_n * pack_size_k * WEIGHT_BITS / 32,
            ],
        )?;
        let dim = |v: i64| -> Result<u32> {
            u32::try_from(v).map_err(|_| Error::new(format!("launch value {v} out of range")))
        };
        let device = self.function.device();
        let config = LaunchConfig {
            grid: [
                dim((shape_n + 63) / 64)?,
                dim((shape_k + 63) / 64)?,
                dim(experts)?,
            ],
            block: [32, 1, 1],
            shared_bytes: 0,
            stream: Stream::current(device)?,
            cooperative: false,
            programmatic_serialization: false,
        };
        self.function.launch(
            &config,
            &[
                KernelArg::Tensor(inputs),
                KernelArg::Tensor(&out),
                KernelArg::NullPtr,
                KernelArg::U32(dim(shape_n)?),
                KernelArg::U32(dim(shape_k)?),
                KernelArg::U32(dim(shape_n)?),
                KernelArg::U32(dim(shape_k)?),
                KernelArg::U32(INTERLEAVE_MODE),
            ],
        )?;
        Ok(out)
    }
}

/// `transform_humming_weight_scale` for group scales applied on B
/// (`to_apply_on_c=False`, not blockwise, no MX/UMMA): the scale `[E, N, G]`
/// transposed to `[E, G, N]`, with the channels of every run of 64 permuted
/// as `ws.view(-1, 64)[:, perm_new]`, `perm_new[8i + c] = 8c + i`. The
/// bytes of each element are kept.
pub fn permute_group_scales(
    bytes: &[u8],
    experts: usize,
    channels: usize,
    groups: usize,
) -> Result<Vec<u8>> {
    if bytes.len() != experts * channels * groups || channels % 64 != 0 {
        return Err(Error::new(format!(
            "{} scale bytes for [{experts}, {channels}, {groups}] (channels must be a multiple of 64)",
            bytes.len()
        )));
    }
    let mut out = vec![0u8; bytes.len()];
    for e in 0..experts {
        let src = &bytes[e * channels * groups..(e + 1) * channels * groups];
        let dst = &mut out[e * channels * groups..(e + 1) * channels * groups];
        for g in 0..groups {
            for col in 0..channels {
                let (q, i, c) = (col / 64, (col % 64) / 8, col % 8);
                let n = 64 * q + 8 * c + i;
                dst[g * channels + col] = src[n * groups + g];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The torch indexing of `transform_humming_weight_scale`, written out.
    fn reference_permutation(bytes: &[u8], e: usize, n: usize, g: usize) -> Vec<u8> {
        // ws = weight_scale.transpose(-1, -2).contiguous()  -> [E, G, N]
        let mut transposed = vec![0u8; bytes.len()];
        for x in 0..e {
            for c in 0..n {
                for k in 0..g {
                    transposed[(x * g + k) * n + c] = bytes[(x * n + c) * g + k];
                }
            }
        }
        // perm_new = [p + i for i in range(8) for p in [0, 8, ..., 56]]
        let perm: Vec<usize> = (0..8)
            .flat_map(|i| (0..8).map(move |p| 8 * p + i))
            .collect();
        // ws.view(-1, 64)[:, perm_new]
        transposed
            .chunks(64)
            .flat_map(|row| perm.iter().map(move |&j| row[j]))
            .collect()
    }

    #[test]
    fn group_scale_permutation_matches_the_torch_indexing() {
        let (e, n, g) = (2, 128, 3);
        let bytes: Vec<u8> = (0..e * n * g).map(|i| (i * 7 % 251) as u8).collect();
        assert_eq!(
            permute_group_scales(&bytes, e, n, g).unwrap(),
            reference_permutation(&bytes, e, n, g)
        );
        assert!(permute_group_scales(&bytes[1..], e, n, g).is_err());
    }

    #[test]
    fn template_expressions_compare_without_whitespace() {
        assert_eq!(
            compact("weight_repack_nk<\n    4,\n    16,\n    1,\n    0,\n    0,\n    0,\n    0,\n    0,\n    0>"),
            compact(REPACK_FP4_EXPR)
        );
    }
}

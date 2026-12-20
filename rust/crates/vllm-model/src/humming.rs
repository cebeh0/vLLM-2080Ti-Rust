// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The precompiled Humming kernels of the route (`rust/kernels-aot`, output
//! `humming/<key>/{kernel.cubin,runtime.json}`) and the launches the model
//! makes itself. Humming compiles these kernels at run time (NVRTC); the port
//! loads the cubins the kernels-aot build produced from the same sources and
//! checked against the reference's own builds.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use serde_json::Value;
use vllm_sys::cubin::{kernel_names, CubinFunction, CubinModule, KernelArg, LaunchConfig};
use vllm_sys::{Arg, DType, Device, Error, Result, Stream, Tensor};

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
    /// The dataclass fields of the kernel object, as Python printed them
    /// (e.g. `block_shape` = `"[8, 256, 32]"`).
    pub fields: BTreeMap<String, String>,
}

impl HummingKernel {
    pub fn cubin_path(&self) -> PathBuf {
        self.dir.join("kernel.cubin")
    }

    /// Humming's cache hash of the kernel: the name of its directory.
    pub fn hash(&self) -> Option<&str> {
        self.dir.file_name().and_then(|n| n.to_str())
    }

    /// A field holding a list of integers, e.g. `block_shape`.
    pub fn int_list_field(&self, key: &str) -> Result<Vec<i64>> {
        let text = self
            .fields
            .get(key)
            .ok_or_else(|| Error::new(format!("{}: no field {key}", self.dir.display())))?;
        let inner = text
            .strip_prefix('[')
            .and_then(|t| t.strip_suffix(']'))
            .ok_or_else(|| Error::new(format!("{}: {key} = {text}", self.dir.display())))?;
        inner
            .split(',')
            .map(|v| {
                v.trim()
                    .parse()
                    .map_err(|_| Error::new(format!("{}: {key} = {text}", self.dir.display())))
            })
            .collect()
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
                let fields = record["fields"]
                    .as_object()
                    .map(|f| {
                        f.iter()
                            .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned())))
                            .collect()
                    })
                    .unwrap_or_default();
                kernels.push(HummingKernel {
                    dir: entry.path(),
                    class: field("class")?,
                    name: field("name")?,
                    kernel_expr: field("kernel_expr")?,
                    fields,
                });
            }
        }
        Ok(Self { kernels })
    }

    pub fn kernels(&self) -> &[HummingKernel] {
        &self.kernels
    }

    /// The one kernel object of `class` in the cubin with Humming hash
    /// `hash`.
    pub fn by_hash(&self, class: &str, hash: &str) -> Result<&HummingKernel> {
        let mut found = self
            .kernels
            .iter()
            .filter(|k| k.class == class && k.hash() == Some(hash));
        match (found.next(), found.next()) {
            (Some(k), None) => Ok(k),
            (None, _) => Err(Error::new(format!(
                "no Humming kernel {class} with hash {hash} in the kernels-aot output"
            ))),
            (Some(_), Some(_)) => Err(Error::new(format!(
                "Humming hash {hash} holds several {class} objects"
            ))),
        }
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

const GEMM_CLASS: &str = "humming.kernel.humming.HummingKernel";
const PROCESS_INPUT_CLASS: &str = "humming.kernel.process_input.ProcessInputKernel";
/// The table file `moe_tables.py` writes and kernels-aot's `build.py`
/// copies into its output.
pub const MOE_TABLES_FILE: &str = "moe-tables.json";

/// One row of a GEMM dispatch table: `lo < m <= hi` launches `kernel` on
/// `num_sms` SMs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GemmRow {
    pub lo: i64,
    pub hi: i64,
    /// Humming hash of the cubin.
    pub kernel: String,
    pub num_sms: i64,
}

/// One row of the process-input table: `lo < rows <= hi` runs `primary`
/// (and `secondary` after it, for two-stage quantization).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessInputRow {
    pub lo: i64,
    pub hi: i64,
    pub primary: String,
    pub secondary: Option<String>,
}

/// The MoE dispatch tables Humming builds at start-up for every MoE layer of
/// the route (`HummingKernel.prepare_kernels` with the SM75 heuristic and
/// vLLM's stream-K override, `ProcessInputKernel.prepare_kernels`), taken
/// from the reference's launches by `kernels-aot/humming/moe_tables.py`.
/// Kernels are named by their Humming hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeTables {
    pub w13: Vec<GemmRow>,
    pub w2: Vec<GemmRow>,
    pub process_input: Vec<ProcessInputRow>,
}

impl MoeTables {
    /// Reads `<dir>/moe-tables.json`.
    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.join(MOE_TABLES_FILE);
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let json: Value = serde_json::from_str(&text)
            .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let bad = |what: &str| Error::new(format!("{}: {what}", path.display()));
        let int = |row: &Value, key: &str| row[key].as_i64().ok_or_else(|| bad(key));
        let hash =
            |row: &Value, key: &str| row[key].as_str().map(str::to_owned).ok_or_else(|| bad(key));
        let gemm = |key: &str| -> Result<Vec<GemmRow>> {
            json[key]
                .as_array()
                .ok_or_else(|| bad(key))?
                .iter()
                .map(|row| {
                    Ok(GemmRow {
                        lo: int(row, "lo")?,
                        hi: int(row, "hi")?,
                        kernel: hash(row, "kernel")?,
                        num_sms: int(row, "num_sms")?,
                    })
                })
                .collect()
        };
        let process_input = json["process_input"]
            .as_array()
            .ok_or_else(|| bad("process_input"))?
            .iter()
            .map(|row| {
                Ok(ProcessInputRow {
                    lo: int(row, "lo")?,
                    hi: int(row, "hi")?,
                    primary: hash(row, "primary")?,
                    secondary: match &row["secondary"] {
                        Value::Null => None,
                        _ => Some(hash(row, "secondary")?),
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            w13: gemm("w13")?,
            w2: gemm("w2")?,
            process_input,
        })
    }
}

/// A table of the launcher as `configs` wants it: CPU int64 rows of four.
#[derive(Debug)]
pub struct LauncherTable {
    pub configs: Tensor,
    /// `block_shape[0]` of each row's kernel, for `moe_align_block_size`.
    block_m: Vec<(i64, i64, i64)>,
}

impl LauncherTable {
    /// `config["block_shape"][0]` of the row with `lo < m <= hi`, as
    /// `prepare_humming_moe_kwargs` looks it up; 64 without a row.
    pub fn block_size(&self, m: i64) -> i64 {
        self.block_m
            .iter()
            .find(|&&(lo, hi, _)| m > lo && m <= hi)
            .map_or(64, |&(_, _, b)| b)
    }
}

/// Registers a cubin with the reference's Humming launcher
/// (`humming::register_kernel` or `register_process_input_kernel`) and
/// returns the launcher's kernel id. Registration is idempotent per path.
fn register(op: &str, path: &Path) -> Result<i64> {
    let path = path
        .to_str()
        .ok_or_else(|| Error::new(format!("{}: path is not UTF-8", path.display())))?;
    let values = ops::op(op, "")?.call(&[Arg::Str(path)])?;
    match values.first() {
        Some(vllm_sys::Value::Int(id)) => Ok(*id),
        other => Err(Error::new(format!("{op}({path}) returned {other:?}"))),
    }
}

/// The MoE dispatch of the route, registered with the launcher: the
/// `configs` tables of the w13 GEMM, the w2 GEMM and process_input.
#[derive(Debug)]
pub struct MoeDispatch {
    pub w13: LauncherTable,
    pub w2: LauncherTable,
    pub process_input: Tensor,
}

impl MoeDispatch {
    /// Registers every kernel the tables name (from the kernels-aot output)
    /// and builds the launcher tables with the returned ids.
    pub fn register(kernels: &HummingKernels, tables: &MoeTables) -> Result<Self> {
        let mut ids: HashMap<String, i64> = HashMap::new();
        let mut gemm = |rows: &[GemmRow]| -> Result<LauncherTable> {
            if rows.first().map(|r| r.lo) != Some(0) {
                return Err(Error::new("GEMM table must start at m = 0"));
            }
            let mut values = Vec::with_capacity(rows.len() * 4);
            let mut block_m = Vec::with_capacity(rows.len());
            for row in rows {
                let kernel = kernels.by_hash(GEMM_CLASS, &row.kernel)?;
                let id = match ids.get(&row.kernel) {
                    Some(&id) => id,
                    None => {
                        let id = register("humming::register_kernel", &kernel.cubin_path())?;
                        ids.insert(row.kernel.clone(), id);
                        id
                    }
                };
                let block = kernel.int_list_field("block_shape")?;
                let Some(&m) = block.first() else {
                    return Err(Error::new(format!("{}: empty block_shape", row.kernel)));
                };
                values.extend([row.lo, row.hi, id, row.num_sms]);
                block_m.push((row.lo, row.hi, m));
            }
            let n = values.len() as i64;
            Ok(LauncherTable {
                configs: Tensor::from_slice(&values, &[n], Device::Cpu)?,
                block_m,
            })
        };
        let w13 = gemm(&tables.w13)?;
        let w2 = gemm(&tables.w2)?;
        let mut values = Vec::with_capacity(tables.process_input.len() * 4);
        for row in &tables.process_input {
            let id_of = |hash: &str| -> Result<i64> {
                let kernel = kernels.by_hash(PROCESS_INPUT_CLASS, hash)?;
                register(
                    "humming::register_process_input_kernel",
                    &kernel.cubin_path(),
                )
            };
            let primary = id_of(&row.primary)?;
            let secondary = match &row.secondary {
                Some(hash) => id_of(hash)?,
                None => -1,
            };
            values.extend([row.lo, row.hi, primary, secondary]);
        }
        let n = values.len() as i64;
        Ok(Self {
            w13,
            w2,
            process_input: Tensor::from_slice(&values, &[n], Device::Cpu)?,
        })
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

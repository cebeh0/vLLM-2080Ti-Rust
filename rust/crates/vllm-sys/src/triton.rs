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

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use half::{bf16, f16};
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

/// Name of a torch dtype in Triton signatures (`*fp16`, `*fp8e4nv`, ...), as
/// `native_specialize_impl` of Triton 3.8 writes it for a tensor argument.
pub fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::U8 => "u8",
        DType::I8 => "i8",
        DType::I16 => "i16",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::F16 => "fp16",
        DType::F32 => "fp32",
        DType::F64 => "fp64",
        DType::Bool => "u1",
        DType::BF16 => "bf16",
        DType::F8E5M2 => "fp8e5",
        DType::F8E4M3 => "fp8e4nv",
        DType::U16 => "u16",
        DType::U32 => "u32",
        DType::U64 => "u64",
    }
}

/// One argument of `kernel[grid](...)`, as the Python caller passes it.
/// Constexpr parameters take the same values (Triton binds them by position
/// too); strings and Triton dtypes only occur there.
#[derive(Debug, Clone, Copy)]
pub enum TritonArg<'a> {
    Tensor(&'a Tensor),
    /// A Python int below 2^63.
    Int(i64),
    /// A Python int of at least 2^63 (Triton type `u64`).
    UInt(u64),
    Float(f64),
    Bool(bool),
    None,
    /// A `str` constexpr.
    Str(&'a str),
    /// A `tl.dtype` constexpr, by its `str()` (`"fp16"`, `"fp32"`, ...).
    Dtype(&'a str),
}

/// Launch options given to `kernel[grid](..., num_warps=, num_stages=)`;
/// the defaults are those of Triton 3.8's `CUDAOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TritonOptions {
    pub num_warps: u32,
    pub num_stages: u32,
}

impl Default for TritonOptions {
    fn default() -> Self {
        Self {
            num_warps: 4,
            num_stages: 3,
        }
    }
}

/// One parameter of a Triton JIT function, from kernels-aot's `params.py`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Param {
    name: String,
    constexpr: bool,
    annotation: Option<String>,
    do_not_specialize: bool,
    do_not_specialize_on_alignment: bool,
    is_const: bool,
}

/// The specialization of one parameter: Triton type plus `tt.divisibility`
/// (16) or a constexpr value (canonical JSON).
///
/// `One` is a type-annotated integer argument equal to 1: Triton's binder
/// keeps the value in the key (`("i32", 1)`) but compiles the argument as a
/// runtime value without attribute, so the specialization data lists no
/// attribute for it. The cubin equals the `Plain` one, the cache entry
/// differs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Spec {
    Divisible(String),
    Plain(String),
    One(String),
    Const(String),
}

/// Everything Triton's in-memory kernel cache keys a compiled variant on
/// (`compute_cache_key`: specialization list and launch options), up to the
/// difference between `''` and `None` specializations, which compile to the
/// same kernel.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct VariantKey {
    specs: Vec<Spec>,
    num_warps: u32,
    num_stages: u32,
}

#[derive(Debug, Clone)]
struct Variant {
    /// Triton cache directory of the variant (`<base32 key>`).
    cache_dir: String,
    /// Kernel (cubin function) name.
    kernel: String,
    /// Triton type per parameter, `constexpr` for those not passed.
    types: Vec<String>,
}

#[derive(Debug, Default)]
struct JitFunction {
    params: Vec<Param>,
    wrappers: Vec<String>,
    variants: HashMap<VariantKey, Variant>,
}

/// The precompiled Triton variants of a route (kernels-aot output directory:
/// `manifest.jsonl`, `kernels.jsonl`, and a Triton cache layout
/// `<key>/<kernel>.{cubin,json}`), selected per launch the way Triton 3.8's
/// `JITFunction.run` would find them in its cache. A launch whose
/// specialization was not built is an error that names it: there is no JIT.
#[derive(Debug)]
pub struct TritonCache {
    dir: PathBuf,
    functions: HashMap<String, JitFunction>,
    loaded: RefCell<HashMap<(i32, String), Rc<TritonKernel>>>,
}

fn canonical(json: &Json) -> String {
    serde_json::to_string(json).unwrap_or_default()
}

/// Parses the output of Python's `json.dumps`, which writes non-finite
/// floats as the bare tokens `NaN`, `Infinity` and `-Infinity` (a constexpr
/// of `-inf` occurs in the route). They come back as the strings `"NaN"`,
/// `"Infinity"` and `"-Infinity"`, which is also how a non-finite
/// `TritonArg::Float` constexpr is keyed.
pub fn python_json(text: &str) -> Result<Json> {
    let mut out = String::with_capacity(text.len());
    let mut in_string = false;
    let mut escaped = false;
    let mut rest = text;
    while let Some(ch) = rest.chars().next() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else if ch == '"' {
            in_string = true;
        } else if let Some(token) = ["-Infinity", "Infinity", "NaN"]
            .into_iter()
            .find(|t| rest.starts_with(t))
        {
            out.push('"');
            out.push_str(token);
            out.push('"');
            rest = &rest[token.len()..];
            continue;
        }
        out.push(ch);
        rest = &rest[ch.len_utf8()..];
    }
    serde_json::from_str(&out).map_err(|e| Error::new(format!("invalid JSON: {e}")))
}

impl TritonCache {
    pub fn open(dir: &Path) -> Result<Self> {
        let err = |msg: String| Error::new(format!("{}: {msg}", dir.display()));
        let read = |name: &str| {
            std::fs::read_to_string(dir.join(name)).map_err(|e| err(format!("{name}: {e}")))
        };
        let mut functions: HashMap<String, JitFunction> = HashMap::new();
        for line in read("kernels.jsonl")?.lines() {
            let entry: Json =
                serde_json::from_str(line).map_err(|e| err(format!("kernels.jsonl: {e}")))?;
            let name = entry["name"]
                .as_str()
                .ok_or_else(|| err("kernels.jsonl: entry without name".into()))?;
            let params = entry["params"]
                .as_array()
                .ok_or_else(|| err(format!("kernels.jsonl: {name} has no params")))?
                .iter()
                .map(|p| {
                    let flag = |key: &str| p[key].as_bool().unwrap_or(false);
                    Ok(Param {
                        name: p["name"]
                            .as_str()
                            .ok_or_else(|| err(format!("{name}: parameter without name")))?
                            .to_owned(),
                        constexpr: flag("constexpr"),
                        annotation: p["annotation"].as_str().map(str::to_owned),
                        do_not_specialize: flag("do_not_specialize"),
                        do_not_specialize_on_alignment: flag("do_not_specialize_on_alignment"),
                        is_const: flag("is_const"),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let wrappers = entry["wrappers"]
                .as_array()
                .map(|w| {
                    w.iter()
                        .filter_map(|x| x.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            functions.insert(
                name.to_owned(),
                JitFunction {
                    params,
                    wrappers,
                    variants: HashMap::new(),
                },
            );
        }
        for line in read("manifest.jsonl")?.lines() {
            let entry: Json =
                serde_json::from_str(line).map_err(|e| err(format!("manifest.jsonl: {e}")))?;
            if entry.get("error").is_some() {
                continue;
            }
            let field = |key: &str| {
                entry[key]
                    .as_str()
                    .ok_or_else(|| err(format!("manifest.jsonl: entry without {key}")))
            };
            let data = python_json(field("specialization_data")?)
                .map_err(|e| err(format!("specialization data: {}", e.message())))?;
            let name = data["name"]
                .as_str()
                .ok_or_else(|| err("specialization data without name".into()))?;
            let function = functions
                .get_mut(name)
                .ok_or_else(|| err(format!("{name} is in manifest.jsonl, not in kernels.jsonl")))?;
            let (key, types) = variant_key(&data, &function.params)
                .map_err(|e| err(format!("{name}: {}", e.message())))?;
            let variant = Variant {
                cache_dir: field("cache_dir")?.to_owned(),
                kernel: field("kernel")?.to_owned(),
                types,
            };
            if let Some(prev) = function.variants.get(&key) {
                if prev.cache_dir != variant.cache_dir {
                    return Err(err(format!(
                        "{name}: variants {} and {} have the same launch key",
                        prev.cache_dir, variant.cache_dir
                    )));
                }
                continue;
            }
            function.variants.insert(key, variant);
        }
        Ok(Self {
            dir: dir.to_owned(),
            functions,
            loaded: RefCell::new(HashMap::new()),
        })
    }

    /// Number of distinct variants of `function` (`<module>.<qualname>`).
    pub fn variant_count(&self, function: &str) -> usize {
        self.functions.get(function).map_or(0, |f| f.variants.len())
    }

    /// The cache directories of the variants launched so far, sorted (for
    /// tests).
    pub fn launched_variants(&self) -> Vec<String> {
        let mut dirs: Vec<String> = (self.loaded.borrow().keys())
            .map(|(_, dir)| dir.clone())
            .collect();
        dirs.sort();
        dirs.dedup();
        dirs
    }

    /// Decorators around `function`'s JITFunction (`Heuristics`,
    /// `Autotuner`), outermost first: their choices must be made by the
    /// caller.
    pub fn wrappers(&self, function: &str) -> Result<&[String]> {
        Ok(&self.function(function)?.wrappers)
    }

    fn function(&self, name: &str) -> Result<&JitFunction> {
        self.functions.get(name).ok_or_else(|| {
            Error::new(format!(
                "Triton function {name} is not in {}",
                self.dir.display()
            ))
        })
    }

    /// The variant Triton 3.8 would run for `function(*args, num_warps=,
    /// num_stages=)`, as (cache directory, types per parameter).
    fn variant_for(
        &self,
        function: &str,
        args: &[TritonArg<'_>],
        options: TritonOptions,
    ) -> Result<(&JitFunction, &Variant)> {
        let f = self.function(function)?;
        let err = |msg: String| Error::new(format!("Triton function {function}: {msg}"));
        if args.len() != f.params.len() {
            return Err(err(format!(
                "{} arguments given, the kernel has {} parameters",
                args.len(),
                f.params.len()
            )));
        }
        let specs = f
            .params
            .iter()
            .zip(args)
            .map(|(p, a)| {
                launch_spec(p, a).map_err(|e| err(format!("{}: {}", p.name, e.message())))
            })
            .collect::<Result<Vec<_>>>()?;
        let key = VariantKey {
            specs,
            num_warps: options.num_warps,
            num_stages: options.num_stages,
        };
        let variant = f.variants.get(&key).ok_or_else(|| {
            err(format!(
                "no precompiled variant for {key:?}; add the specialization to the route's kernels-aot recipe"
            ))
        })?;
        Ok((f, variant))
    }

    /// Triton cache directory (`<base32 key>`) of the variant a launch with
    /// these arguments runs.
    pub fn cache_dir_for(
        &self,
        function: &str,
        args: &[TritonArg<'_>],
        options: TritonOptions,
    ) -> Result<&str> {
        Ok(&self.variant_for(function, args, options)?.1.cache_dir)
    }

    /// `function[grid](*args, num_warps=, num_stages=)` on `device` (all
    /// tensor arguments must be there), with the variant Triton would have
    /// compiled for these arguments.
    pub fn launch(
        &self,
        device: i32,
        function: &str,
        grid: [u32; 3],
        args: &[TritonArg<'_>],
        options: TritonOptions,
    ) -> Result<()> {
        let (f, variant) = self.variant_for(function, args, options)?;
        self.launch_in(device, function, f, variant, grid, args)
    }

    /// The variant in cache directory `cache_dir` (one
    /// [`TritonCache::cache_dir_for`] gave) launched with `args`, whatever
    /// variant these arguments would select: a compiled kernel kept from an
    /// earlier launch and called again, as `CPTritonContext` does in the
    /// reference. Its constexpr parameters keep the values it was compiled
    /// with.
    pub fn launch_variant(
        &self,
        device: i32,
        function: &str,
        cache_dir: &str,
        grid: [u32; 3],
        args: &[TritonArg<'_>],
    ) -> Result<()> {
        let f = self.function(function)?;
        let err = |msg: String| Error::new(format!("Triton function {function}: {msg}"));
        if args.len() != f.params.len() {
            return Err(err(format!(
                "{} arguments given, the kernel has {} parameters",
                args.len(),
                f.params.len()
            )));
        }
        let variant = f
            .variants
            .values()
            .find(|v| v.cache_dir == cache_dir)
            .ok_or_else(|| err(format!("no precompiled variant in {cache_dir}")))?;
        self.launch_in(device, function, f, variant, grid, args)
    }

    fn launch_in(
        &self,
        device: i32,
        function: &str,
        f: &JitFunction,
        variant: &Variant,
        grid: [u32; 3],
        args: &[TritonArg<'_>],
    ) -> Result<()> {
        let err = |msg: String| Error::new(format!("Triton function {function}: {msg}"));
        let mut kernel_args = Vec::with_capacity(args.len());
        for ((p, a), ty) in f.params.iter().zip(args).zip(&variant.types) {
            if let TritonArg::Tensor(t) = a {
                if t.device()? != Device::Cuda(device) {
                    return Err(err(format!(
                        "{}: tensor on {:?}, the launch is on cuda:{device}",
                        p.name,
                        t.device()?
                    )));
                }
            }
            if ty == "constexpr" {
                continue;
            }
            kernel_args
                .push(kernel_arg(ty, a).map_err(|e| err(format!("{}: {}", p.name, e.message())))?);
        }
        let kernel = self.kernel(device, variant)?;
        kernel.launch(grid, &kernel_args)
    }

    fn kernel(&self, device: i32, variant: &Variant) -> Result<Rc<TritonKernel>> {
        let id = (device, variant.cache_dir.clone());
        if let Some(k) = self.loaded.borrow().get(&id) {
            return Ok(Rc::clone(k));
        }
        let entry = self.dir.join(&variant.cache_dir);
        let read_err =
            |what: &str, e: std::io::Error| Error::new(format!("{}: {what}: {e}", entry.display()));
        let meta = std::fs::read_to_string(entry.join(format!("{}.json", variant.kernel)))
            .map_err(|e| read_err("metadata", e))?;
        let cubin = std::fs::read(entry.join(format!("{}.cubin", variant.kernel)))
            .map_err(|e| read_err("cubin", e))?;
        let kernel = Rc::new(TritonKernel::load(
            device,
            &cubin,
            TritonMetadata::from_json(&meta)?,
        )?);
        self.loaded.borrow_mut().insert(id, Rc::clone(&kernel));
        Ok(kernel)
    }
}

/// Launch key and per-parameter types of one compiled variant, from its
/// specialization data (`serialize_specialization_data`).
fn variant_key(data: &Json, params: &[Param]) -> Result<(VariantKey, Vec<String>)> {
    let n_params = params.len();
    let types = parameter_types(data, params)?;
    // Constant and attribute keys are argument paths ([index]; nested paths
    // only occur for tuple arguments, which these kernels do not take).
    let index_of = |path: &Json| -> Result<usize> {
        let p = path
            .as_array()
            .filter(|p| p.len() == 1)
            .and_then(|p| p[0].as_u64())
            .ok_or_else(|| Error::new(format!("unsupported argument path {path}")))?;
        usize::try_from(p).map_err(|_| Error::new("argument path out of range"))
    };
    let mut constants: HashMap<usize, String> = HashMap::new();
    let keys = data["constant_keys"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let vals = data["constant_vals"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    for (k, v) in keys.iter().zip(&vals) {
        let v = match v.get("constexpr") {
            Some(inner) if v.as_object().is_some_and(|o| o.len() == 1) => inner.clone(),
            _ => v.clone(),
        };
        constants.insert(index_of(k)?, canonical(&v));
    }
    let mut divisible = vec![false; n_params];
    // Triton lists no attributes for an argument whose key carries no
    // alignment: an unspecialized one (`None`) or a type-annotated integer
    // keyed on the value 1 (see Spec::One).
    let mut listed = vec![false; n_params];
    let keys = data["attrs_keys"].as_array().cloned().unwrap_or_default();
    let vals = data["attrs_vals"].as_array().cloned().unwrap_or_default();
    for (k, v) in keys.iter().zip(&vals) {
        let i = index_of(k)?;
        if i < n_params {
            listed[i] = true;
        }
        let attrs = v.as_array().cloned().unwrap_or_default();
        for attr in attrs {
            match (attr[0].as_str(), attr[1].as_u64()) {
                (Some("tt.divisibility"), Some(16)) if i < n_params => divisible[i] = true,
                _ => {
                    return Err(Error::new(format!(
                        "unsupported attribute {attr} on argument {i}"
                    )))
                }
            }
        }
    }
    let mut specs = Vec::with_capacity(n_params);
    for (i, ty) in types.iter().enumerate() {
        specs.push(if ty == "constexpr" {
            Spec::Const(
                constants
                    .get(&i)
                    .cloned()
                    .ok_or_else(|| Error::new(format!("constexpr argument {i} has no value")))?,
            )
        } else if divisible[i] {
            Spec::Divisible(ty.clone())
        } else if !listed[i] && keeps_annotated_spec(&params[i]) {
            Spec::One(ty.clone())
        } else {
            Spec::Plain(ty.clone())
        });
    }
    let options = &data["options"];
    let opt = |key: &str| -> Result<u32> {
        options[key]
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| Error::new(format!("options.{key} missing")))
    };
    Ok((
        VariantKey {
            specs,
            num_warps: opt("num_warps")?,
            num_stages: opt("num_stages")?,
        },
        types,
    ))
}

/// Parameter types in parameter order (the signature object keeps it: the
/// crate enables serde_json's preserve_order), checked against the names
/// from kernels.jsonl.
fn parameter_types(data: &Json, params: &[Param]) -> Result<Vec<String>> {
    let signature = data["signature"]
        .as_object()
        .ok_or_else(|| Error::new("specialization data without signature"))?;
    let names: Vec<&str> = signature.keys().map(String::as_str).collect();
    let expected: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
    if names != expected {
        return Err(Error::new(format!(
            "signature parameters {names:?} differ from kernels.jsonl {expected:?}"
        )));
    }
    signature
        .iter()
        .map(|(name, ty)| {
            ty.as_str()
                .map(str::to_owned)
                .ok_or_else(|| Error::new(format!("signature type of {name} is not a string")))
        })
        .collect()
}

/// What Triton 3.8's binder computes for one argument
/// (`create_function_from_signature` around `native_specialize_impl`).
fn launch_spec(p: &Param, a: &TritonArg<'_>) -> Result<Spec> {
    if p.constexpr {
        return Ok(Spec::Const(canonical(&constexpr_json(a)?)));
    }
    let specialize = !p.do_not_specialize;
    let align = !p.do_not_specialize_on_alignment;
    let native = native_spec(a, p.is_const, specialize, align)?;
    let Some(annotation) = &p.annotation else {
        return Ok(native);
    };
    // The annotation replaces the type; where the specialization is kept
    // (`(annotation,) + specialize_impl(...)[1:]`), an int equal to 1 keeps
    // the value 1 in the key but stays a runtime argument.
    let keeps = keeps_annotated_spec(p);
    Ok(match native {
        Spec::Divisible(_) if keeps => Spec::Divisible(annotation.clone()),
        Spec::Const(v) if keeps && v == "1" => Spec::One(annotation.clone()),
        _ => Spec::Plain(annotation.clone()),
    })
}

/// Whether Triton's binder keeps the runtime specialization of a
/// type-annotated parameter: not for float and bool annotations, nor for a
/// parameter that is not specialized.
fn keeps_annotated_spec(p: &Param) -> bool {
    let Some(annotation) = &p.annotation else {
        return false;
    };
    !p.do_not_specialize
        && !(annotation == "u1" || annotation.starts_with("fp") || annotation.starts_with("bf"))
}

fn constexpr_json(a: &TritonArg<'_>) -> Result<Json> {
    Ok(match *a {
        TritonArg::Int(v) => Json::from(v),
        TritonArg::UInt(v) => Json::from(v),
        TritonArg::Float(v) if v.is_nan() => Json::String("NaN".to_owned()),
        TritonArg::Float(v) if v.is_infinite() => {
            Json::String(if v < 0.0 { "-Infinity" } else { "Infinity" }.to_owned())
        }
        TritonArg::Float(v) => serde_json::Number::from_f64(v)
            .map(Json::Number)
            .ok_or_else(|| Error::new(format!("constexpr float {v} has no JSON form")))?,
        TritonArg::Bool(v) => Json::Bool(v),
        TritonArg::None => Json::Null,
        TritonArg::Str(s) | TritonArg::Dtype(s) => Json::String(s.to_owned()),
        TritonArg::Tensor(_) => return Err(Error::new("a tensor cannot be a constexpr")),
    })
}

fn native_spec(a: &TritonArg<'_>, is_const: bool, specialize: bool, align: bool) -> Result<Spec> {
    let by_divisibility = |ty: String, divisible: bool| {
        if specialize && align && divisible {
            Spec::Divisible(ty)
        } else {
            Spec::Plain(ty)
        }
    };
    Ok(match *a {
        TritonArg::Tensor(t) => {
            let ty = format!(
                "*{}{}",
                if is_const { "k" } else { "" },
                dtype_name(t.dtype()?)
            );
            by_divisibility(ty, t.data_ptr()? % 16 == 0)
        }
        TritonArg::Int(1) if specialize => Spec::Const("1".to_owned()),
        TritonArg::Int(v) => {
            let ty = if i64::from(i32::MIN) <= v && v <= i64::from(i32::MAX) {
                "i32"
            } else {
                "i64"
            };
            by_divisibility(ty.to_owned(), v % 16 == 0)
        }
        TritonArg::UInt(v) if v <= i64::MAX as u64 => {
            return native_spec(&TritonArg::Int(v as i64), is_const, specialize, align)
        }
        TritonArg::UInt(v) => by_divisibility("u64".to_owned(), v % 16 == 0),
        TritonArg::Float(_) => Spec::Plain("fp32".to_owned()),
        TritonArg::Bool(_) => Spec::Plain("u1".to_owned()),
        TritonArg::None => Spec::Const("null".to_owned()),
        TritonArg::Str(_) | TritonArg::Dtype(_) => {
            return Err(Error::new(
                "strings and dtypes are only valid for constexpr parameters",
            ))
        }
    })
}

/// Packs one runtime argument the way Triton 3.8's launcher (`driver.c`,
/// `extraction_map`) does for the parameter's type.
fn kernel_arg<'a>(ty: &str, a: &TritonArg<'a>) -> Result<KernelArg<'a>> {
    let int = |a: &TritonArg<'_>| -> Result<i128> {
        match *a {
            TritonArg::Int(v) => Ok(i128::from(v)),
            TritonArg::UInt(v) => Ok(i128::from(v)),
            TritonArg::Bool(v) => Ok(i128::from(v)),
            _ => Err(Error::new(format!("{a:?} is not an integer for type {ty}"))),
        }
    };
    let float = |a: &TritonArg<'_>| -> Result<f64> {
        match *a {
            TritonArg::Float(v) => Ok(v),
            TritonArg::Int(v) => Ok(v as f64),
            TritonArg::Bool(v) => Ok(f64::from(u8::from(v))),
            _ => Err(Error::new(format!("{a:?} is not a number for type {ty}"))),
        }
    };
    macro_rules! ranged {
        ($t:ty, $variant:ident) => {{
            let v = int(a)?;
            <$t>::try_from(v)
                .map(KernelArg::$variant)
                .map_err(|_| Error::new(format!("{v} out of range for {ty}")))?
        }};
    }
    Ok(match ty {
        _ if ty.starts_with('*') => match *a {
            TritonArg::Tensor(t) => KernelArg::Tensor(t),
            _ => return Err(Error::new(format!("{a:?} is not a tensor for type {ty}"))),
        },
        // driver.c stores i1 as int32 and u1 as uint32, but the kernel's
        // parameter is one byte and cuLaunchKernel copies that many: the
        // kernel receives the low byte, which is what one byte passes here.
        "i1" => ranged!(i8, I8),
        "u1" => ranged!(u8, U8),
        "i8" => ranged!(i8, I8),
        "i16" => ranged!(i16, I16),
        "i32" => ranged!(i32, I32),
        "i64" => ranged!(i64, I64),
        "u8" => ranged!(u8, U8),
        "u16" => ranged!(u16, U16),
        "u32" => ranged!(u32, U32),
        "u64" => ranged!(u64, U64),
        // PyFloat_Pack2: round to nearest even.
        "fp16" => KernelArg::F16(f16::from_f64(float(a)?)),
        // (float)double, then the upper 16 bits: truncation, not rounding.
        "bf16" => KernelArg::BF16(bf16::from_bits(((float(a)? as f32).to_bits() >> 16) as u16)),
        "fp32" | "f32" => KernelArg::F32(float(a)? as f32),
        "fp64" => KernelArg::F64(float(a)?),
        _ => {
            return Err(Error::new(format!(
                "unsupported Triton parameter type {ty}"
            )))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(ty: &str) -> Spec {
        Spec::Divisible(ty.to_owned())
    }
    fn p(ty: &str) -> Spec {
        Spec::Plain(ty.to_owned())
    }
    fn c(v: &str) -> Spec {
        Spec::Const(v.to_owned())
    }
    fn o(ty: &str) -> Spec {
        Spec::One(ty.to_owned())
    }

    /// `native_specialize_impl(BaseBackend, v, False, specialize, align)` of
    /// the reference image's Triton 3.8.0, measured for
    /// (specialize, align) = (True, True), (False, True), (True, False).
    #[test]
    fn scalar_specialization_matches_triton() {
        let two = |e: u32| 1i128 << e;
        let cases: Vec<(i128, [Spec; 3])> = vec![
            (0, [d("i32"), p("i32"), p("i32")]),
            (1, [c("1"), p("i32"), c("1")]),
            (2, [p("i32"), p("i32"), p("i32")]),
            (16, [d("i32"), p("i32"), p("i32")]),
            (17, [p("i32"), p("i32"), p("i32")]),
            (-16, [d("i32"), p("i32"), p("i32")]),
            (-1, [p("i32"), p("i32"), p("i32")]),
            (two(31) - 1, [p("i32"), p("i32"), p("i32")]),
            (two(31), [d("i64"), p("i64"), p("i64")]),
            (two(31) + 16, [d("i64"), p("i64"), p("i64")]),
            (two(32), [d("i64"), p("i64"), p("i64")]),
            (two(63) - 16, [d("i64"), p("i64"), p("i64")]),
            (two(63), [d("u64"), p("u64"), p("u64")]),
            (two(63) + 16, [d("u64"), p("u64"), p("u64")]),
            (two(64) - 16, [d("u64"), p("u64"), p("u64")]),
            (-two(31), [d("i32"), p("i32"), p("i32")]),
            (-two(31) - 16, [d("i64"), p("i64"), p("i64")]),
        ];
        for (v, expected) in cases {
            let arg = match i64::try_from(v) {
                Ok(v) => TritonArg::Int(v),
                Err(_) => TritonArg::UInt(u64::try_from(v).unwrap()),
            };
            for ((specialize, align), want) in [(true, true), (false, true), (true, false)]
                .into_iter()
                .zip(expected)
            {
                assert_eq!(
                    native_spec(&arg, false, specialize, align).unwrap(),
                    want,
                    "{v} specialize={specialize} align={align}"
                );
            }
        }
        for (arg, want) in [
            (TritonArg::Bool(true), p("u1")),
            (TritonArg::Bool(false), p("u1")),
            (TritonArg::None, c("null")),
            (TritonArg::Float(1.0), p("fp32")),
            (TritonArg::Float(0.5), p("fp32")),
            (TritonArg::Float(16.0), p("fp32")),
        ] {
            for (specialize, align) in [(true, true), (false, true), (true, false)] {
                assert_eq!(native_spec(&arg, false, specialize, align).unwrap(), want);
            }
        }
    }

    fn param(name: &str) -> Param {
        Param {
            name: name.to_owned(),
            constexpr: false,
            annotation: None,
            do_not_specialize: false,
            do_not_specialize_on_alignment: false,
            is_const: false,
        }
    }

    /// create_function_from_signature: an annotation replaces the type and
    /// keeps the specialization unless it names a float or bool type, or the
    /// parameter is not specialized; an int equal to 1 then keeps the value
    /// in the key but stays a runtime argument.
    #[test]
    fn annotations_follow_the_binder() {
        let i64p = Param {
            annotation: Some("i64".to_owned()),
            ..param("stride")
        };
        assert_eq!(launch_spec(&i64p, &TritonArg::Int(16)).unwrap(), d("i64"));
        assert_eq!(launch_spec(&i64p, &TritonArg::Int(17)).unwrap(), p("i64"));
        assert_eq!(launch_spec(&i64p, &TritonArg::Int(1)).unwrap(), o("i64"));
        let dns = Param {
            do_not_specialize: true,
            ..i64p.clone()
        };
        assert_eq!(launch_spec(&dns, &TritonArg::Int(16)).unwrap(), p("i64"));
        assert_eq!(launch_spec(&dns, &TritonArg::Int(1)).unwrap(), p("i64"));
        let fp = Param {
            annotation: Some("fp32".to_owned()),
            ..param("scale")
        };
        assert_eq!(launch_spec(&fp, &TritonArg::Int(16)).unwrap(), p("fp32"));
        let plain = Param {
            do_not_specialize: true,
            ..param("n")
        };
        assert_eq!(launch_spec(&plain, &TritonArg::Int(1)).unwrap(), p("i32"));
        let constexpr = Param {
            constexpr: true,
            ..param("BLOCK")
        };
        assert_eq!(launch_spec(&constexpr, &TritonArg::Int(1)).unwrap(), c("1"));
        assert_eq!(
            launch_spec(&constexpr, &TritonArg::Int(64)).unwrap(),
            c("64")
        );
        assert_eq!(
            launch_spec(&constexpr, &TritonArg::Bool(true)).unwrap(),
            c("true")
        );
        assert_eq!(
            launch_spec(&constexpr, &TritonArg::Float(1e-6)).unwrap(),
            c("1e-6")
        );
        assert_eq!(
            launch_spec(&constexpr, &TritonArg::None).unwrap(),
            c("null")
        );
        assert_eq!(
            launch_spec(&constexpr, &TritonArg::Dtype("fp16")).unwrap(),
            c("\"fp16\"")
        );
        let inf = python_json(r#"{"v": [-Infinity, Infinity, NaN, "NaN in -Infinity \" text"]}"#)
            .unwrap();
        assert_eq!(
            inf["v"],
            serde_json::json!(["-Infinity", "Infinity", "NaN", "NaN in -Infinity \" text"])
        );
        assert_eq!(
            launch_spec(&constexpr, &TritonArg::Float(f64::NEG_INFINITY)).unwrap(),
            c(&canonical(&inf["v"][0]))
        );
    }

    /// A captured entry of the route's specs.jsonl
    /// (moe_fused_mul_sum_kernel), read back as a launch key.
    #[test]
    fn specialization_data_becomes_a_launch_key() {
        let data: Json = serde_json::from_str(
            r#"{"name": "m.moe_fused_mul_sum_kernel",
                "signature": {"inputs_ptr": "*fp16", "topk_weights_ptr": "*fp32",
                  "outputs_ptr": "*fp16", "top_ids_ptr": "*i32", "expert_map_ptr": "constexpr",
                  "num_valid_tokens_ptr": "constexpr", "stride_m": "i32",
                  "has_topk_ids": "constexpr", "has_expert_map": "constexpr",
                  "has_num_valid": "constexpr", "already_weighted": "constexpr",
                  "top_k": "constexpr", "hidden_size": "constexpr", "BLOCK_K": "constexpr"},
                "constant_keys": [[4], [5], [7], [8], [9], [10], [11], [12], [13]],
                "constant_vals": [null, null, true, false, false, true, 8, 2048, 2048],
                "attrs_keys": [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9], [10], [11], [12], [13]],
                "attrs_vals": [[["tt.divisibility", 16]], [["tt.divisibility", 16]],
                  [["tt.divisibility", 16]], [["tt.divisibility", 16]], [], [],
                  [["tt.divisibility", 16]], [], [], [], [], [], [], []],
                "options": {"num_warps": 8, "num_stages": 3}}"#,
        )
        .unwrap();
        let names = [
            "inputs_ptr",
            "topk_weights_ptr",
            "outputs_ptr",
            "top_ids_ptr",
            "expert_map_ptr",
            "num_valid_tokens_ptr",
            "stride_m",
            "has_topk_ids",
            "has_expert_map",
            "has_num_valid",
            "already_weighted",
            "top_k",
            "hidden_size",
            "BLOCK_K",
        ];
        let mut params: Vec<Param> = names.iter().map(|n| param(n)).collect();
        for p in &mut params[7..] {
            p.constexpr = true;
        }
        let (key, types) = variant_key(&data, &params).unwrap();
        assert_eq!(
            key.specs,
            [
                d("*fp16"),
                d("*fp32"),
                d("*fp16"),
                d("*i32"),
                c("null"),
                c("null"),
                d("i32"),
                c("true"),
                c("false"),
                c("false"),
                c("true"),
                c("8"),
                c("2048"),
                c("2048"),
            ]
        );
        assert_eq!((key.num_warps, key.num_stages), (8, 3));
        assert_eq!(types[6], "i32");
        // The launch side: the same values, as the Python caller passes them.
        let args = [
            TritonArg::None,
            TritonArg::None,
            TritonArg::Int(2048),
            TritonArg::Bool(true),
            TritonArg::Bool(false),
            TritonArg::Bool(false),
            TritonArg::Bool(true),
            TritonArg::Int(8),
            TritonArg::Int(2048),
            TritonArg::Int(2048),
        ];
        for (i, a) in args.iter().enumerate() {
            assert_eq!(
                launch_spec(&params[i + 4], a).unwrap(),
                key.specs[i + 4],
                "{}",
                names[i + 4]
            );
        }
        // Reordered signature: refused.
        params.swap(0, 1);
        assert!(variant_key(&data, &params).is_err());
    }

    /// Two captured variants of _causal_conv1d_update_kernel, cut down to
    /// three parameters: `batch` is annotated `i32` and was 1 in one of them,
    /// which Triton keys as `("i32", 1)` and lists without attribute;
    /// `num_reqs` is not specialized (`None`, also without attribute).
    #[test]
    fn annotated_value_one_is_its_own_variant() {
        let data = |batch_listed: bool| -> Json {
            let (keys, vals) = if batch_listed {
                ("[[0], [1]]", r#"[[["tt.divisibility", 16]], []]"#)
            } else {
                ("[[0]]", r#"[[["tt.divisibility", 16]]]"#)
            };
            serde_json::from_str(&format!(
                r#"{{"name": "m.k", "signature": {{"x_ptr": "*fp16", "batch": "i32", "num_reqs": "i32"}},
                    "constant_keys": [], "constant_vals": [],
                    "attrs_keys": {keys}, "attrs_vals": {vals},
                    "options": {{"num_warps": 4, "num_stages": 3}}}}"#
            ))
            .unwrap()
        };
        let params = [
            param("x_ptr"),
            Param {
                annotation: Some("i32".to_owned()),
                ..param("batch")
            },
            Param {
                do_not_specialize: true,
                ..param("num_reqs")
            },
        ];
        let (plain, _) = variant_key(&data(true), &params).unwrap();
        let (one, _) = variant_key(&data(false), &params).unwrap();
        assert_eq!(plain.specs, [d("*fp16"), p("i32"), p("i32")]);
        assert_eq!(one.specs, [d("*fp16"), o("i32"), p("i32")]);
        for (v, want) in [(1, o("i32")), (17, p("i32")), (16, d("i32"))] {
            assert_eq!(launch_spec(&params[1], &TritonArg::Int(v)).unwrap(), want);
        }
        for v in [1, 16, 17] {
            assert_eq!(
                launch_spec(&params[2], &TritonArg::Int(v)).unwrap(),
                p("i32")
            );
        }
    }

    fn bits(a: KernelArg<'_>) -> (u32, u64) {
        let raw = a.to_raw();
        (raw.size, raw.bits)
    }

    /// driver.c: i1/u1 as the low byte that the kernel's one-byte parameter
    /// receives, fp16 rounded (PyFloat_Pack2), bf16 truncated from float,
    /// fp32 rounded from double.
    #[test]
    fn scalars_are_packed_like_the_triton_launcher() {
        assert_eq!(
            bits(kernel_arg("u1", &TritonArg::Bool(true)).unwrap()),
            (1, 1)
        );
        assert_eq!(
            bits(kernel_arg("i1", &TritonArg::Bool(false)).unwrap()),
            (1, 0)
        );
        assert_eq!(
            bits(kernel_arg("i64", &TritonArg::Int(-2)).unwrap()),
            (8, u64::MAX - 1)
        );
        assert!(kernel_arg("i32", &TritonArg::Int(1 << 40)).is_err());
        // bf16 has 7 fraction bits: 1 + 2^-7 + 2^-8 truncates to 1 + 2^-7
        // (0x3f81), where rounding to nearest even would give 0x3f82.
        let v = 1.0 + 2f64.powi(-7) + 2f64.powi(-8);
        assert_eq!(
            bits(kernel_arg("bf16", &TritonArg::Float(v)).unwrap()),
            (2, 0x3f81)
        );
        // fp16 has 10 fraction bits: 1 + 2^-11 is a tie, rounded to even (1.0).
        let v = 1.0 + 2f64.powi(-11);
        assert_eq!(
            bits(kernel_arg("fp16", &TritonArg::Float(v)).unwrap()),
            (2, 0x3c00)
        );
        let v = 1.0 + 2f64.powi(-11) + 2f64.powi(-12);
        assert_eq!(
            bits(kernel_arg("fp16", &TritonArg::Float(v)).unwrap()),
            (2, 0x3c01)
        );
        let v = 0.1f64;
        assert_eq!(
            bits(kernel_arg("fp32", &TritonArg::Float(v)).unwrap()),
            (4, u64::from(0.1f32.to_bits()))
        );
    }
}

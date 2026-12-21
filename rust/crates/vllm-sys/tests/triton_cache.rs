// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Variant selection of `TritonCache` over a kernels-aot build
//! (RUSTPORT_TRITON_AOT, mounted by cargo-in-reference.sh): for every built
//! variant Triton can reach, the arguments a Python caller would pass for its
//! specialization must select exactly that variant. Host tensors only, no
//! GPU.

use std::collections::HashMap;
use std::path::PathBuf;

use serde_json::Value as Json;
use vllm_sys::triton::{python_json, TritonArg, TritonCache, TritonOptions};
use vllm_sys::{Arg, DType, Device, Operator, Tensor, Value};

fn aot_dir() -> PathBuf {
    std::env::var_os("RUSTPORT_TRITON_AOT")
        .map(PathBuf::from)
        .expect("RUSTPORT_TRITON_AOT is not set (rust/scripts/cargo-in-reference.sh sets it)")
}

fn dtype(name: &str) -> DType {
    match name {
        "u8" => DType::U8,
        "i8" => DType::I8,
        "i16" => DType::I16,
        "i32" => DType::I32,
        "i64" => DType::I64,
        "fp16" => DType::F16,
        "fp32" => DType::F32,
        "fp64" => DType::F64,
        "u1" => DType::Bool,
        "bf16" => DType::BF16,
        "fp8e5" => DType::F8E5M2,
        "fp8e4nv" => DType::F8E4M3,
        "u16" => DType::U16,
        "u32" => DType::U32,
        "u64" => DType::U64,
        other => panic!("no torch dtype for Triton type {other}"),
    }
}

/// A 16-byte aligned host tensor and a view of it one element further on.
struct Pointers {
    aligned: Tensor,
    shifted: Tensor,
}

impl Pointers {
    fn new(dt: DType) -> Self {
        let aligned = Tensor::empty(&[64], dt, Device::Cpu).unwrap();
        assert_eq!(aligned.data_ptr().unwrap() % 16, 0);
        let slice = Operator::find("aten::slice", "Tensor").unwrap();
        let out = slice
            .call(&[
                Arg::Tensor(&aligned),
                Arg::Int(0),
                Arg::Int(1),
                Arg::Int(64),
                Arg::Int(1),
            ])
            .unwrap();
        let Some(Value::Tensor(shifted)) = out.into_iter().next() else {
            panic!("aten::slice returned no tensor");
        };
        assert_ne!(shifted.data_ptr().unwrap() % 16, 0);
        Self { aligned, shifted }
    }
}

#[test]
fn every_built_variant_is_selected_by_its_own_arguments() {
    let dir = aot_dir();
    let cache = TritonCache::open(&dir).expect("open kernels-aot output");
    let mut params: HashMap<String, Vec<Json>> = HashMap::new();
    for line in std::fs::read_to_string(dir.join("kernels.jsonl"))
        .unwrap()
        .lines()
    {
        let entry: Json = serde_json::from_str(line).unwrap();
        params.insert(
            entry["name"].as_str().unwrap().to_owned(),
            entry["params"].as_array().unwrap().clone(),
        );
    }
    let mut pointers: HashMap<DType, Pointers> = HashMap::new();
    let mut checked = 0;
    let mut skipped = 0;
    for line in std::fs::read_to_string(dir.join("manifest.jsonl"))
        .unwrap()
        .lines()
    {
        let entry: Json = serde_json::from_str(line).unwrap();
        let data = python_json(entry["specialization_data"].as_str().unwrap()).unwrap();
        let name = data["name"].as_str().unwrap();
        let signature = data["signature"].as_object().unwrap();
        let constants: HashMap<u64, Json> = data["constant_keys"]
            .as_array()
            .unwrap()
            .iter()
            .zip(data["constant_vals"].as_array().unwrap())
            .map(|(k, v)| (k[0].as_u64().unwrap(), v.clone()))
            .collect();
        // Triton lists no attributes for an unspecialized argument or for a
        // type-annotated integer it keyed on the value 1; the latter is
        // passed as 1.
        let (divisible, listed): (Vec<bool>, Vec<bool>) = {
            let mut d = vec![false; signature.len()];
            let mut l = vec![false; signature.len()];
            for (k, v) in data["attrs_keys"]
                .as_array()
                .unwrap()
                .iter()
                .zip(data["attrs_vals"].as_array().unwrap())
            {
                let i = k[0].as_u64().unwrap() as usize;
                d[i] = !v.as_array().unwrap().is_empty();
                l[i] = true;
            }
            (d, l)
        };
        let kernel_params = &params[name];
        // kernels-aot's enumerate.py combines divisibility and the value 1
        // without knowing do_not_specialize(_on_alignment); variants that
        // need such a specialization of such a parameter are never selected
        // by Triton and are only counted.
        let flag = |i: usize, key: &str| kernel_params[i][key].as_bool().unwrap_or(false);
        let unreachable = signature.values().enumerate().any(|(i, ty)| {
            if flag(i, "constexpr") {
                return false;
            }
            let dns = flag(i, "do_not_specialize");
            let dnsa = flag(i, "do_not_specialize_on_alignment");
            (divisible[i] && (dns || dnsa)) || (ty == "constexpr" && dns)
        });
        if unreachable {
            skipped += 1;
            continue;
        }
        for (ty, _) in signature.values().filter_map(|t| t.as_str()).zip(0..) {
            if let Some(dt) = ty.strip_prefix('*') {
                pointers
                    .entry(dtype(dt.trim_start_matches('k')))
                    .or_insert_with(|| Pointers::new(dtype(dt.trim_start_matches('k'))));
            }
        }
        let mut args: Vec<TritonArg<'_>> = Vec::with_capacity(signature.len());
        for (i, ty) in signature.values().enumerate() {
            let ty = ty.as_str().unwrap();
            let annotated = !kernel_params[i]["annotation"].is_null();
            let specialized = !flag(i, "do_not_specialize");
            let div = divisible[i];
            let arg = if ty == "constexpr" {
                match &constants[&(i as u64)] {
                    Json::Null => TritonArg::None,
                    Json::Bool(b) => TritonArg::Bool(*b),
                    Json::Number(n) if n.is_i64() => TritonArg::Int(n.as_i64().unwrap()),
                    Json::Number(n) => TritonArg::Float(n.as_f64().unwrap()),
                    Json::String(s) if s == "-Infinity" => TritonArg::Float(f64::NEG_INFINITY),
                    Json::String(s) if s == "Infinity" => TritonArg::Float(f64::INFINITY),
                    Json::String(s) if s == "NaN" => TritonArg::Float(f64::NAN),
                    Json::String(s) => TritonArg::Str(s),
                    other => panic!("{name}: unsupported constexpr {other}"),
                }
            } else if let Some(dt) = ty.strip_prefix('*') {
                let p = &pointers[&dtype(dt.trim_start_matches('k'))];
                TritonArg::Tensor(if div { &p.aligned } else { &p.shifted })
            } else {
                match ty {
                    "i32" | "i64" if annotated && specialized && !listed[i] => TritonArg::Int(1),
                    "i32" => TritonArg::Int(if div { 16 } else { 17 }),
                    "i64" if annotated => TritonArg::Int(if div { 16 } else { 17 }),
                    "i64" => TritonArg::Int(if div { 1 << 32 } else { (1 << 32) + 1 }),
                    "u64" => TritonArg::UInt(if div { 1 << 63 } else { (1 << 63) + 1 }),
                    "u1" => TritonArg::Bool(true),
                    "fp32" | "fp16" | "bf16" | "fp64" => TritonArg::Float(0.5),
                    other => panic!("{name}: unsupported runtime type {other}"),
                }
            };
            args.push(arg);
        }
        let options = TritonOptions {
            num_warps: data["options"]["num_warps"].as_u64().unwrap() as u32,
            num_stages: data["options"]["num_stages"].as_u64().unwrap() as u32,
        };
        let selected = cache
            .cache_dir_for(name, &args, options)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(selected, entry["cache_dir"].as_str().unwrap(), "{name}");
        checked += 1;
    }
    assert!(checked > 0);
    eprintln!("{checked} variants select themselves, {skipped} are unreachable");
}

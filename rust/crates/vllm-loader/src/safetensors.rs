// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! One `.safetensors` file: header parsing and positioned reads.
//!
//! Format (safetensors 0.4+): an 8-byte little-endian header length `n`, `n`
//! bytes of JSON mapping tensor names to `{dtype, shape, data_offsets}` (plus
//! an optional `__metadata__` string map), then the data. `data_offsets` are
//! `[begin, end)` relative to the start of the data and must cover it without
//! gaps or overlaps, each exactly the tensor's byte size.

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::Value;
use vllm_sys::{file, DType, Error, Result};

/// Largest header the reader accepts (the format itself allows 100 MB).
const MAX_HEADER: u64 = 100 << 20;

/// Location and type of one tensor in a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Absolute byte offset of the first element in the file.
    pub offset: u64,
    /// Size in bytes.
    pub len: u64,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Maps a safetensors dtype string to the libtorch dtype.
pub fn parse_dtype(s: &str) -> Result<DType> {
    Ok(match s {
        "BOOL" => DType::Bool,
        "U8" => DType::U8,
        "I8" => DType::I8,
        "I16" => DType::I16,
        "I32" => DType::I32,
        "I64" => DType::I64,
        "F16" => DType::F16,
        "BF16" => DType::BF16,
        "F32" => DType::F32,
        "F64" => DType::F64,
        "F8_E4M3" => DType::F8E4M3,
        "F8_E5M2" => DType::F8E5M2,
        other => return Err(Error::new(format!("unsupported safetensors dtype {other}"))),
    })
}

/// An open safetensors file with its parsed header.
#[derive(Debug)]
pub struct SafetensorsFile {
    path: PathBuf,
    file: File,
    tensors: BTreeMap<String, TensorInfo>,
    metadata: BTreeMap<String, String>,
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let err = |msg: String| Error::new(format!("{}: {msg}", path.display()));
        let file = File::open(path).map_err(|e| err(format!("open: {e}")))?;
        let file_len = file
            .metadata()
            .map_err(|e| err(format!("stat: {e}")))?
            .len();
        let mut len_bytes = [0u8; 8];
        file.read_exact_at(&mut len_bytes, 0)
            .map_err(|e| err(format!("header length: {e}")))?;
        let header_len = u64::from_le_bytes(len_bytes);
        if header_len > MAX_HEADER || 8 + header_len > file_len {
            return Err(err(format!("header length {header_len} out of range")));
        }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact_at(&mut header, 8)
            .map_err(|e| err(format!("header: {e}")))?;
        let json: Value =
            serde_json::from_slice(&header).map_err(|e| err(format!("header JSON: {e}")))?;
        let object = json
            .as_object()
            .ok_or_else(|| err("header is not a JSON object".into()))?;
        let data_start = 8 + header_len;
        let data_len = file_len - data_start;

        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        let mut ranges = Vec::new();
        for (name, entry) in object {
            if name == "__metadata__" {
                let map = entry
                    .as_object()
                    .ok_or_else(|| err("__metadata__ is not an object".into()))?;
                for (k, v) in map {
                    let v = v
                        .as_str()
                        .ok_or_else(|| err(format!("__metadata__.{k} is not a string")))?;
                    metadata.insert(k.clone(), v.to_owned());
                }
                continue;
            }
            let field = |key: &str| {
                entry
                    .get(key)
                    .ok_or_else(|| err(format!("{name}: missing {key}")))
            };
            let dtype = parse_dtype(
                field("dtype")?
                    .as_str()
                    .ok_or_else(|| err(format!("{name}: dtype is not a string")))?,
            )
            .map_err(|e| err(format!("{name}: {}", e.message())))?;
            let shape = field("shape")?
                .as_array()
                .ok_or_else(|| err(format!("{name}: shape is not an array")))?
                .iter()
                .map(|d| {
                    d.as_u64()
                        .and_then(|d| usize::try_from(d).ok())
                        .ok_or_else(|| err(format!("{name}: bad dimension {d}")))
                })
                .collect::<Result<Vec<usize>>>()?;
            let offsets = field("data_offsets")?
                .as_array()
                .filter(|a| a.len() == 2)
                .ok_or_else(|| err(format!("{name}: data_offsets is not a pair")))?;
            let begin = offsets[0]
                .as_u64()
                .ok_or_else(|| err(format!("{name}: bad begin offset")))?;
            let end = offsets[1]
                .as_u64()
                .ok_or_else(|| err(format!("{name}: bad end offset")))?;
            let numel = shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                .ok_or_else(|| err(format!("{name}: element count overflows")))?;
            let expected = numel
                .checked_mul(dtype.size_in_bytes() as u64)
                .ok_or_else(|| err(format!("{name}: byte size overflows")))?;
            if end < begin || end - begin != expected || end > data_len {
                return Err(err(format!(
                    "{name}: data_offsets [{begin}, {end}) do not hold {expected} bytes within {data_len}"
                )));
            }
            ranges.push((begin, end, name.clone()));
            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    offset: data_start + begin,
                    len: expected,
                },
            );
        }
        ranges.sort();
        let mut covered = 0;
        for (begin, end, name) in &ranges {
            if *begin != covered {
                return Err(err(format!(
                    "{name}: data at {begin} leaves a gap or overlap at {covered}"
                )));
            }
            covered = *end;
        }
        if covered != data_len {
            return Err(err(format!(
                "tensors cover {covered} of {data_len} data bytes"
            )));
        }
        Ok(Self {
            path: path.to_owned(),
            file,
            tensors,
            metadata,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::new(format!("{}: no tensor {name}", self.path.display())))
    }

    /// Reads `dst.len()` bytes at absolute file offset `offset`.
    pub fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.file.read_exact_at(dst, offset).map_err(|e| {
            Error::new(format!(
                "{}: read of {} bytes at {offset}: {e}",
                self.path.display(),
                dst.len()
            ))
        })
    }

    /// [`SafetensorsFile::read_at`] without the disk: false if the page cache
    /// lacks some of the bytes, and then `dst` may hold anything.
    pub fn read_cached(&self, offset: u64, dst: &mut [u8]) -> bool {
        file::read_cached(&self.file, offset, dst)
    }

    /// Announces a read of `len` bytes at absolute file offset `offset`: what
    /// is not in the page cache starts to come from the disk.
    pub fn will_need(&self, offset: u64, len: u64) -> Result<()> {
        file::will_need(&self.file, offset, len).map_err(|e| {
            Error::new(format!(
                "{}: posix_fadvise of {len} bytes at {offset}: {e}",
                self.path.display()
            ))
        })
    }

    /// All bytes of a tensor.
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let info = self.info(name)?;
        let mut out = vec![0u8; info.len as usize];
        self.read_at(info.offset, &mut out)?;
        Ok(out)
    }

    /// Bytes of `info` narrowed to `[start, start + len)` along `dim`, in
    /// row-major order (what `tensor.narrow(dim, start, len)` holds).
    pub fn read_narrow(
        &self,
        info: &TensorInfo,
        dim: usize,
        start: usize,
        len: usize,
    ) -> Result<Vec<u8>> {
        let shape = &info.shape;
        let end = start.checked_add(len);
        if dim >= shape.len() || end.map_or(true, |end| end > shape[dim]) {
            return Err(Error::new(format!(
                "{}: narrow({dim}, {start}, {len}) out of range for shape {shape:?}",
                self.path.display()
            )));
        }
        // The other dimensions of a tensor without elements may be anything.
        if info.len == 0 {
            return Ok(Vec::new());
        }
        let elem = info.dtype.size_in_bytes();
        let inner: usize = shape[dim + 1..].iter().product::<usize>() * elem;
        let outer: usize = shape[..dim].iter().product();
        let run = len * inner;
        let stride = shape[dim] * inner;
        let mut out = vec![0u8; outer * run];
        if run == 0 {
            return Ok(out);
        }
        for (o, chunk) in out.chunks_mut(run).enumerate() {
            let offset = info.offset + (o * stride + start * inner) as u64;
            self.read_at(offset, chunk)?;
        }
        Ok(out)
    }
}

// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A checkpoint directory: all its safetensors files behind one name index.
//!
//! The directory's `model.safetensors.index.json` (`weight_map`) decides
//! which files belong to the checkpoint, as in vLLM's
//! `filter_duplicate_safetensors_files`; without an index every
//! `*.safetensors` file of the directory is used. Every tensor must live in
//! exactly one file and, with an index, in the file the index names.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use vllm_sys::{DType, Device, Error, Result, Tensor};

use crate::safetensors::{SafetensorsFile, TensorInfo};

/// Tensor bytes on the host, row-major, with dtype and shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl HostTensor {
    pub fn sizes(&self) -> Vec<i64> {
        self.shape.iter().map(|&d| d as i64).collect()
    }

    /// Copies the bytes into a new contiguous tensor on `device`.
    pub fn to_tensor(&self, device: Device) -> Result<Tensor> {
        Tensor::from_bytes(&self.bytes, &self.sizes(), self.dtype, device)
    }

    /// `tensor.narrow(dim, start, len)`, copied into a new row-major tensor.
    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<HostTensor> {
        let in_range = start
            .checked_add(len)
            .is_some_and(|end| dim < self.shape.len() && end <= self.shape[dim]);
        if !in_range {
            return Err(Error::new(format!(
                "narrow({dim}, {start}, {len}) out of range for shape {:?}",
                self.shape
            )));
        }
        let elem = self.dtype.size_in_bytes();
        let inner = self.shape[dim + 1..].iter().product::<usize>() * elem;
        let outer: usize = self.shape[..dim].iter().product();
        if outer * self.shape[dim] * inner != self.bytes.len() {
            return Err(Error::new(format!(
                "{} bytes for shape {:?} of {:?}",
                self.bytes.len(),
                self.shape,
                self.dtype
            )));
        }
        let run = len * inner;
        let stride = self.shape[dim] * inner;
        let mut bytes = Vec::with_capacity(outer * run);
        for o in 0..outer {
            let from = o * stride + start * inner;
            bytes.extend_from_slice(&self.bytes[from..from + run]);
        }
        let mut shape = self.shape.clone();
        shape[dim] = len;
        Ok(HostTensor {
            dtype: self.dtype,
            shape,
            bytes,
        })
    }

    /// `torch.cat(parts, dim=0)`: parts of one dtype whose shapes agree after
    /// dimension 0.
    pub fn cat_rows(parts: &[HostTensor]) -> Result<HostTensor> {
        let first = parts
            .first()
            .ok_or_else(|| Error::new("cat_rows of no tensors"))?;
        if first.shape.is_empty() {
            return Err(Error::new("cat_rows of zero-dimensional tensors"));
        }
        let mut rows = 0;
        let mut bytes = Vec::with_capacity(parts.iter().map(|p| p.bytes.len()).sum());
        for part in parts {
            if part.dtype != first.dtype || part.shape.get(1..) != first.shape.get(1..) {
                return Err(Error::new(format!(
                    "cat_rows: {:?} {:?} does not fit {:?} {:?}",
                    part.dtype, part.shape, first.dtype, first.shape
                )));
            }
            rows += part.shape[0];
            bytes.extend_from_slice(&part.bytes);
        }
        let mut shape = first.shape.clone();
        shape[0] = rows;
        Ok(HostTensor {
            dtype: first.dtype,
            shape,
            bytes,
        })
    }
}

#[derive(Debug)]
pub struct Checkpoint {
    dir: PathBuf,
    files: Vec<SafetensorsFile>,
    index: BTreeMap<String, usize>,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self> {
        let err = |msg: String| Error::new(format!("{}: {msg}", dir.display()));
        let index_path = dir.join("model.safetensors.index.json");
        let mut weight_map: Option<BTreeMap<String, String>> = None;
        let mut names: Vec<String> = if index_path.exists() {
            let text =
                std::fs::read_to_string(&index_path).map_err(|e| err(format!("index: {e}")))?;
            let json: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| err(format!("index JSON: {e}")))?;
            let map = json
                .get("weight_map")
                .and_then(|m| m.as_object())
                .ok_or_else(|| err("index has no weight_map".into()))?;
            let mut wm = BTreeMap::new();
            for (k, v) in map {
                let v = v
                    .as_str()
                    .ok_or_else(|| err(format!("weight_map.{k} is not a string")))?;
                wm.insert(k.clone(), v.to_owned());
            }
            let mut files: Vec<String> = wm.values().cloned().collect();
            files.sort();
            files.dedup();
            weight_map = Some(wm);
            files
        } else {
            let mut files = Vec::new();
            for entry in std::fs::read_dir(dir).map_err(|e| err(format!("list: {e}")))? {
                let entry = entry.map_err(|e| err(format!("list: {e}")))?;
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.ends_with(".safetensors") {
                    files.push(name);
                }
            }
            files.sort();
            files
        };
        if names.is_empty() {
            return Err(err("no safetensors files".into()));
        }
        let mut files = Vec::with_capacity(names.len());
        let mut index = BTreeMap::new();
        for (i, name) in names.drain(..).enumerate() {
            let file = SafetensorsFile::open(&dir.join(&name))?;
            for tensor in file.tensors().keys() {
                if let Some(prev) = index.insert(tensor.clone(), i) {
                    return Err(err(format!(
                        "{tensor} is in both {} and {name}",
                        files_name(&files, prev)
                    )));
                }
                if let Some(wm) = &weight_map {
                    if wm.get(tensor) != Some(&name) {
                        return Err(err(format!(
                            "{tensor} is in {name}, the index says {:?}",
                            wm.get(tensor)
                        )));
                    }
                }
            }
            files.push(file);
        }
        if let Some(wm) = &weight_map {
            if let Some(missing) = wm.keys().find(|k| !index.contains_key(*k)) {
                return Err(err(format!("index names {missing}, which no file holds")));
            }
        }
        Ok(Self {
            dir: dir.to_owned(),
            files,
            index,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Tensor names in sorted order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Result<(&SafetensorsFile, &TensorInfo)> {
        let &i = self
            .index
            .get(name)
            .ok_or_else(|| Error::new(format!("{}: no tensor {name}", self.dir.display())))?;
        let file = &self.files[i];
        Ok((file, file.info(name)?))
    }

    pub fn read(&self, name: &str) -> Result<HostTensor> {
        let (file, info) = self.info(name)?;
        let mut bytes = vec![0u8; info.len as usize];
        file.read_at(info.offset, &mut bytes)?;
        Ok(HostTensor {
            dtype: info.dtype,
            shape: info.shape.clone(),
            bytes,
        })
    }

    /// `tensor.narrow(dim, start, len)` of a stored tensor.
    pub fn read_narrow(
        &self,
        name: &str,
        dim: usize,
        start: usize,
        len: usize,
    ) -> Result<HostTensor> {
        let (file, info) = self.info(name)?;
        let bytes = file.read_narrow(info, dim, start, len)?;
        let mut shape = info.shape.clone();
        shape[dim] = len;
        Ok(HostTensor {
            dtype: info.dtype,
            shape,
            bytes,
        })
    }
}

fn files_name(files: &[SafetensorsFile], i: usize) -> String {
    files
        .get(i)
        .map(|f| f.path().display().to_string())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iota(shape: &[usize]) -> HostTensor {
        let n: usize = shape.iter().product();
        HostTensor {
            dtype: DType::U8,
            shape: shape.to_vec(),
            bytes: (0..n).map(|i| i as u8).collect(),
        }
    }

    #[test]
    fn narrow_takes_the_torch_slice() {
        let t = iota(&[2, 3, 4]);
        let rows = t.narrow(1, 1, 2).unwrap();
        assert_eq!(rows.shape, [2, 2, 4]);
        assert_eq!(
            rows.bytes,
            [4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23]
        );
        let cols = t.narrow(2, 3, 1).unwrap();
        assert_eq!(cols.shape, [2, 3, 1]);
        assert_eq!(cols.bytes, [3, 7, 11, 15, 19, 23]);
        assert!(t.narrow(1, 2, 2).is_err());
        assert!(t.narrow(3, 0, 1).is_err());
    }

    #[test]
    fn cat_rows_appends_along_dim_zero() {
        let a = iota(&[1, 2]);
        let b = iota(&[2, 2]);
        let c = HostTensor::cat_rows(&[a.clone(), b]).unwrap();
        assert_eq!(c.shape, [3, 2]);
        assert_eq!(c.bytes, [0, 1, 0, 1, 2, 3]);
        assert!(HostTensor::cat_rows(&[a, iota(&[1, 3])]).is_err());
        assert!(HostTensor::cat_rows(&[]).is_err());
    }
}

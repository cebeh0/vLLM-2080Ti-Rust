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

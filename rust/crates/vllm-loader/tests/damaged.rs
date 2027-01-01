// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Checkpoints that were damaged on their way here, or made by somebody who
//! wishes us ill (see `vllm-text/tests/common/damage.rs`).

#[path = "../../vllm-text/tests/common/damage.rs"]
mod damage;

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use damage::Random;
use serde_json::json;
use vllm_loader::Checkpoint;

const DTYPES: [&str; 12] = [
    "F64", "F32", "F16", "BF16", "F8_E4M3", "I64", "I32", "I16", "I8", "U8", "BOOL", "U4",
];

struct Files {
    index: Option<Vec<u8>>,
    files: Vec<(String, Vec<u8>)>,
}

impl fmt::Debug for Files {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let index = self.index.as_deref().map(String::from_utf8_lossy);
        write!(f, "index {index:?}")?;
        for (name, data) in &self.files {
            write!(f, ", {name}: {}", String::from_utf8_lossy(data))?;
        }
        Ok(())
    }
}

/// A file with a few tensors, and their names.
fn file(random: &mut Random) -> (Vec<u8>, Vec<String>) {
    let (mut header, mut data, mut names) = (json!({}), Vec::new(), Vec::new());
    for number in 0..random.below(5) {
        let dtype = *random.pick(&DTYPES);
        let shape: Vec<usize> = (0..random.below(4)).map(|_| random.below(5)).collect();
        let size = match dtype {
            "F64" | "I64" => 8,
            "F32" | "I32" => 4,
            "F16" | "BF16" | "I16" => 2,
            _ => 1,
        };
        let start = data.len();
        data.resize(start + size * shape.iter().product::<usize>(), number as u8);
        let name = format!("layers.{number}.weight");
        header[&name] = json!({
            "dtype": dtype, "shape": shape, "data_offsets": [start, data.len()],
        });
        names.push(name);
    }
    if random.percent(30) {
        header["__metadata__"] = json!({"format": "pt"});
    }
    if random.percent(60) {
        damage::json(
            random,
            &mut header,
            &[json!({"data_offsets": [0, u64::MAX]})],
        );
    }
    let mut text = header.to_string().into_bytes();
    if random.percent(20) {
        text = damage::bytes(random, &text, &[]);
    }
    let mut file = (text.len() as u64).to_le_bytes().to_vec();
    file.extend(text);
    file.extend(data);
    if random.percent(20) {
        file = damage::bytes(random, &file, &[]);
    }
    (file, names)
}

fn files(random: &mut Random) -> Files {
    let mut map = json!({});
    let count = 1 + random.below(3);
    let files = (0..count).map(|number| {
        let name = match count {
            1 => "model.safetensors".to_owned(),
            _ => format!("model-{number}.safetensors"),
        };
        let (data, names) = file(random);
        for own in names {
            map[own] = json!(name);
        }
        (name, data)
    });
    let files = files.collect();
    let mut index = json!({"metadata": {"total_size": 1}, "weight_map": map});
    if random.percent(50) {
        damage::json(
            random,
            &mut index,
            &[json!(["../model.safetensors", "/etc/passwd", ".", "a\0b"])],
        );
    }
    let index = (count > 1 || random.percent(20)).then(|| index.to_string().into_bytes());
    Files { index, files }
}

/// A checkpoint is refused, or each of its tensors can be read as its header
/// says.
#[test]
fn checkpoints() {
    let root = std::env::temp_dir().join(format!("vllm-loader-{}-damaged", std::process::id()));
    let next = AtomicU64::new(0);
    damage::run("checkpoints", 4000, files, |files| {
        let dir: PathBuf = root.join(next.fetch_add(1, Ordering::Relaxed).to_string());
        std::fs::create_dir_all(&dir).unwrap();
        for (name, data) in &files.files {
            std::fs::write(dir.join(name), data).unwrap();
        }
        if let Some(index) = &files.index {
            std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        }
        let result = read(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        result
    });
    std::fs::remove_dir_all(&root).unwrap();
}

fn read(dir: &std::path::Path) -> Result<&'static str, String> {
    let Ok(checkpoint) = Checkpoint::open(dir) else {
        return Ok("refused");
    };
    for name in checkpoint.names() {
        let (file, info) = checkpoint.info(name).map_err(|e| format!("{name}: {e}"))?;
        if !file.path().starts_with(dir) {
            return Err(format!("reads {}", file.path().display()));
        }
        let size = info.numel() * info.dtype.size_in_bytes();
        let whole = checkpoint.read(name).map_err(|e| format!("{name}: {e}"))?;
        let plain = file.read(name).map_err(|e| format!("{name}: {e}"))?;
        if plain.len() != size || whole.shape != info.shape || whole.bytes != plain {
            return Err(format!("{name}: {} bytes instead of {size}", plain.len()));
        }
        for (dim, &len) in info.shape.iter().enumerate() {
            let part = file.read_narrow(info, dim, len / 2, len - len / 2);
            let same = whole.narrow(dim, len / 2, len - len / 2);
            if part.is_err() || same.is_err() {
                return Err(format!("{name}: half of dimension {dim} cannot be read"));
            }
            if file.read_narrow(info, dim, 1, usize::MAX).is_ok() {
                return Err(format!("{name}: reads behind dimension {dim}"));
            }
        }
    }
    Ok(if checkpoint.is_empty() {
        "empty"
    } else {
        "read"
    })
}

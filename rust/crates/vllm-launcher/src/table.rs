// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Where the N-gram table of the checkpoint goes (`PLE_PLACEMENT`): how large
//! it is and whether the RAM holds it (`tools/ple_placement.py`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde_json::Value;

const GIB: u64 = 1 << 30;
/// `HEADROOM_BYTES`: what `auto` leaves to other programs.
const HEADROOM: u64 = 32 * GIB;
/// `MAX_HEADER_BYTES`.
const MAX_HEADER: u64 = 100_000_000;

/// `engram_bytes`: the bytes of the table in the checkpoint's files, `None`
/// if they cannot tell or there is no table.
pub fn bytes(model_dir: &Path) -> Option<u64> {
    let index = std::fs::read(model_dir.join("model.safetensors.index.json")).ok()?;
    let index: Value = serde_json::from_slice(&index).ok()?;
    let mut files: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (name, file) in index["weight_map"].as_object()? {
        if name.contains(".ple.ple_embedding.ngram_embedding.") {
            files.entry(file.as_str()?).or_default().push(name);
        }
    }
    let mut total = 0u64;
    for (file, names) in files {
        let header = header(&model_dir.join(file))?;
        for name in names {
            let offsets = &header[name]["data_offsets"];
            let (start, end) = (offsets[0].as_u64()?, offsets[1].as_u64()?);
            let len = end.checked_sub(start).filter(|&len| len > 0)?;
            total = total.checked_add(len)?;
        }
    }
    (total > 0).then_some(total)
}

/// The header of a safetensors file.
fn header(file: &Path) -> Option<Value> {
    let mut file = File::open(file).ok()?;
    let mut len = [0; 8];
    file.read_exact(&mut len).ok()?;
    let len = u64::from_le_bytes(len);
    if len > MAX_HEADER {
        return None;
    }
    let mut header = Vec::new();
    file.take(len).read_to_end(&mut header).ok()?;
    serde_json::from_slice(&header).ok()
}

/// `available_ram_bytes`: `MemAvailable`, what programs can still take
/// without swapping.
pub fn available_ram() -> Option<u64> {
    available_in(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

fn available_in(meminfo: &str) -> Option<u64> {
    let line = (meminfo.lines()).find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().next()?.parse().ok()?;
    kib.checked_mul(1024)
}

/// `auto_placement`: whether the table leaves enough RAM. What is not known
/// speaks for the file.
pub fn fits_well(table: Option<u64>, available: Option<u64>) -> bool {
    let left = |(table, available): (u64, u64)| available.checked_sub(table);
    let left = table.zip(available).and_then(left);
    left.is_some_and(|left| left >= HEADROOM)
}

/// Refuses a table that is larger than the RAM that is left. The reference
/// tries it.
pub fn check(table: Option<u64>, available: Option<u64>) -> Result<(), String> {
    match table.zip(available) {
        Some((table, available)) if table > available => {
            let gib = |bytes: u64| bytes as f64 / GIB as f64;
            Err(format!(
                "the N-gram table needs {:.1} GiB of RAM, {:.1} GiB are available; \
                 PLE_PLACEMENT=ssd reads it from the file",
                gib(table),
                gib(available)
            ))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_leaves_room_for_others() {
        let table = 19 * GIB;
        assert!(fits_well(Some(table), Some(table + HEADROOM)));
        assert!(!fits_well(Some(table), Some(table + HEADROOM - 1)));
        assert!(!fits_well(Some(table), Some(1)));
        assert!(!fits_well(None, Some(u64::MAX)));
        assert!(!fits_well(Some(table), None));
    }

    #[test]
    fn a_table_larger_than_the_ram_is_refused() {
        let why = check(Some(19 * GIB), Some(12 * GIB)).unwrap_err();
        assert!(why.contains("19.0 GiB of RAM, 12.0 GiB"), "{why}");
        assert_eq!(check(Some(19 * GIB), Some(19 * GIB)), Ok(()));
        // The start itself finds out.
        assert_eq!(check(Some(19 * GIB), None), Ok(()));
    }

    #[test]
    fn meminfo_is_in_kibibytes() {
        let text = "MemTotal:       64 kB\nMemFree: 1 kB\nMemAvailable:   48 kB\n";
        assert_eq!(available_in(text), Some(48 * 1024));
        assert_eq!(available_in("MemTotal: 64 kB\n"), None);
        assert_eq!(available_in("MemAvailable: many\n"), None);
    }

    #[test]
    fn the_headers_of_the_files_tell_the_size() {
        let dir = std::env::temp_dir().join(format!("launcher-table-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, bytes: &[u8]| std::fs::write(dir.join(name), bytes).unwrap();
        let shard = |header: &str| {
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            bytes
        };
        assert_eq!(bytes(&dir), None);
        let name =
            |n: u32| format!("m.layers.1.ple.ple_embedding.ngram_embedding.shard_{n}.weight");
        let index = format!(
            r#"{{"weight_map":{{"{}":"a","{}":"b","m.layers.1.ple.kv":"c"}}}}"#,
            name(0),
            name(1)
        );
        write("model.safetensors.index.json", index.as_bytes());
        // A file is missing.
        write(
            "a",
            &shard(&format!(r#"{{"{}":{{"data_offsets":[8,40]}}}}"#, name(0))),
        );
        assert_eq!(bytes(&dir), None);
        write(
            "b",
            &shard(&format!(r#"{{"{}":{{"data_offsets":[0,100]}}}}"#, name(1))),
        );
        assert_eq!(bytes(&dir), Some(132));
        write(
            "b",
            &shard(&format!(
                r#"{{"{}":{{"data_offsets":[100,100]}}}}"#,
                name(1)
            )),
        );
        assert_eq!(bytes(&dir), None);
        write("b", &u64::MAX.to_le_bytes());
        assert_eq!(bytes(&dir), None);
        // No table at all.
        write(
            "model.safetensors.index.json",
            br#"{"weight_map":{"x":"a"}}"#,
        );
        assert_eq!(bytes(&dir), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

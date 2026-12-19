// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! safetensors parsing and narrowed reads, against hand-written files and
//! against the `safetensors` and `torch` packages of the reference image.

use std::path::{Path, PathBuf};
use std::process::Command;

use vllm_loader::{Checkpoint, SafetensorsFile};
use vllm_sys::DType;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vllm-loader-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// Writes a safetensors file from (name, dtype, shape, bytes) in the given order.
fn write_file(path: &Path, tensors: &[(&str, &str, &[usize], Vec<u8>)], pad_header: usize) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            (*name).to_owned(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.len()]}),
        );
        offset += bytes.len();
    }
    let mut text = serde_json::to_string(&header).expect("header JSON");
    text.push_str(&" ".repeat(pad_header));
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(text.as_bytes());
    for (_, _, _, bytes) in tensors {
        out.extend_from_slice(bytes);
    }
    std::fs::write(path, out).expect("write safetensors");
}

fn seq(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 7 + 3) as u8).collect()
}

/// Reference narrow over a row-major byte buffer.
fn narrow(
    bytes: &[u8],
    shape: &[usize],
    elem: usize,
    dim: usize,
    start: usize,
    len: usize,
) -> Vec<u8> {
    let inner: usize = shape[dim + 1..].iter().product::<usize>() * elem;
    let outer: usize = shape[..dim].iter().product();
    let mut out = Vec::new();
    for o in 0..outer {
        let base = o * shape[dim] * inner;
        out.extend_from_slice(&bytes[base + start * inner..base + (start + len) * inner]);
    }
    out
}

#[test]
fn parses_header_and_reads_narrowed_tensors() {
    let dir = scratch("parse");
    let path = dir.join("a.safetensors");
    let a = seq(3 * 4 * 2);
    let b = seq(2 * 8);
    let c = seq(2 * 3 * 2);
    write_file(
        &path,
        &[
            ("w.bf16", "BF16", &[3, 4], a.clone()),
            ("ids", "I64", &[2], b.clone()),
            ("fp8", "F8_E4M3", &[2, 3, 2], c.clone()),
        ],
        5,
    );
    let f = SafetensorsFile::open(&path).expect("open");
    assert_eq!(f.tensors().len(), 3);
    let info = f.info("w.bf16").expect("info");
    assert_eq!(
        (info.dtype, info.shape.clone(), info.len),
        (DType::BF16, vec![3, 4], 24)
    );
    assert_eq!(f.info("fp8").expect("info").dtype, DType::F8E4M3);
    assert_eq!(f.read("ids").expect("read"), b);
    assert_eq!(f.read("w.bf16").expect("read"), a);
    for (dim, start, len) in [(0, 1, 2), (1, 1, 2), (1, 0, 4), (0, 0, 0)] {
        let got = f.read_narrow(info, dim, start, len).expect("narrow");
        assert_eq!(
            got,
            narrow(&a, &[3, 4], 2, dim, start, len),
            "narrow({dim}, {start}, {len})"
        );
    }
    let info = f.info("fp8").expect("info");
    for (dim, start, len) in [(0, 1, 1), (1, 1, 2), (2, 1, 1)] {
        let got = f.read_narrow(info, dim, start, len).expect("narrow");
        assert_eq!(
            got,
            narrow(&c, &[2, 3, 2], 1, dim, start, len),
            "narrow({dim}, {start}, {len})"
        );
    }
    assert!(f.read_narrow(info, 3, 0, 1).is_err());
    assert!(f.read_narrow(info, 1, 2, 2).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rejects_inconsistent_files() {
    let dir = scratch("reject");
    // size does not match shape
    let p = dir.join("size.safetensors");
    write_file(&p, &[("x", "F32", &[3], seq(8))], 0);
    assert!(SafetensorsFile::open(&p).is_err());
    // unknown dtype
    let p = dir.join("dtype.safetensors");
    write_file(&p, &[("x", "Q4", &[4], seq(4))], 0);
    assert!(SafetensorsFile::open(&p).is_err());
    // truncated data
    let p = dir.join("trunc.safetensors");
    write_file(&p, &[("x", "U8", &[16], seq(16))], 0);
    let bytes = std::fs::read(&p).expect("read");
    std::fs::write(&p, &bytes[..bytes.len() - 1]).expect("write");
    assert!(SafetensorsFile::open(&p).is_err());
    // trailing bytes no tensor covers
    let p = dir.join("tail.safetensors");
    write_file(&p, &[("x", "U8", &[4], seq(4))], 0);
    let mut bytes = std::fs::read(&p).expect("read");
    bytes.push(0);
    std::fs::write(&p, &bytes).expect("write");
    assert!(SafetensorsFile::open(&p).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

fn python(script: &str, args: &[&str]) -> String {
    let out = Command::new("python3")
        .arg("-c")
        .arg(script)
        .args(args)
        .output()
        .expect("run python3 of the reference image");
    assert!(
        out.status.success(),
        "python failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf-8")
}

/// Files written by the image's safetensors package, narrowed like vLLM's
/// loaders do (`loaded_weight.narrow(dim, start, len)`), compared byte for byte.
#[test]
fn matches_torch_safetensors() {
    let dir = scratch("torch");
    let file = dir.join("t.safetensors");
    let script = r#"
import hashlib, json, sys, torch
from safetensors.torch import save_file
torch.manual_seed(0)
ts = {
    "a.bf16": torch.randn(6, 10).to(torch.bfloat16),
    "b.f32": torch.randn(4, 3, 5),
    "c.fp8": torch.randn(8, 6).to(torch.float8_e4m3fn),
    "d.u8": torch.randint(0, 255, (5, 7), dtype=torch.uint8),
    "e.i64": torch.arange(12, dtype=torch.int64).reshape(3, 4),
}
save_file(ts, sys.argv[1])
cases = []
for name, t in ts.items():
    for dim in range(t.dim()):
        n = t.shape[dim]
        for start, length in ((0, n), (n // 2, n - n // 2), (1, max(n // 3, 1))):
            v = t.narrow(dim, start, length).contiguous().reshape(-1).view(torch.uint8)
            cases.append([name, dim, start, length, hashlib.sha256(v.numpy().tobytes()).hexdigest()])
print(json.dumps(cases))
"#;
    let cases: Vec<(String, usize, usize, usize, String)> =
        serde_json::from_str(&python(script, &[file.to_str().expect("path")])).expect("cases");
    assert!(cases.len() > 20);
    let f = SafetensorsFile::open(&file).expect("open");
    for (name, dim, start, len, want) in cases {
        let info = f.info(&name).expect("info");
        let got = f.read_narrow(info, dim, start, len).expect("narrow");
        assert_eq!(
            sha256_hex(&got),
            want,
            "{name} narrow({dim}, {start}, {len})"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn sha256_hex(bytes: &[u8]) -> String {
    let out = Command::new("python3")
        .arg("-c")
        .arg("import hashlib,sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            use std::io::Write;
            child
                .stdin
                .take()
                .expect("stdin")
                .write_all(bytes)
                .expect("write stdin");
            child.wait_with_output()
        })
        .expect("python3 sha256");
    String::from_utf8(out.stdout)
        .expect("utf-8")
        .trim()
        .to_owned()
}

/// The route's checkpoint (RUSTPORT_MODEL_DIR, mounted by cargo-in-reference.sh):
/// index consistency and a sample of tensors against the safetensors package.
#[test]
fn opens_route_checkpoint() {
    let Some(dir) = std::env::var_os("RUSTPORT_MODEL_DIR").map(PathBuf::from) else {
        panic!("RUSTPORT_MODEL_DIR is not set (rust/scripts/cargo-in-reference.sh sets it)");
    };
    let ckpt = Checkpoint::open(&dir).expect("open checkpoint");
    let script = r#"
import hashlib, json, sys
from safetensors import safe_open
idx = json.load(open(sys.argv[1] + "/model.safetensors.index.json"))["weight_map"]
names = sorted(idx)
pick = [names[i] for i in range(0, len(names), max(len(names) // 40, 1)) if "ngram_embedding.shard" not in names[i]]
pick += ["model.language_model.layers.3.self_attn.q_proj.weight", "lm_head.weight"]
out = {"count": len(names), "tensors": []}
for n in pick:
    with safe_open(sys.argv[1] + "/" + idx[n], "pt") as f:
        t = f.get_tensor(n)
    import torch
    rows = t.shape[0] if t.dim() else 1
    if t.dim():
        t = t.narrow(0, rows // 3, max(rows // 4, 1))
    out["tensors"].append([n, rows // 3, max(rows // 4, 1),
                           hashlib.sha256(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()])
print(json.dumps(out))
"#;
    let want: serde_json::Value =
        serde_json::from_str(&python(script, &[dir.to_str().expect("path")])).expect("json");
    assert_eq!(ckpt.len() as u64, want["count"].as_u64().expect("count"));
    for t in want["tensors"].as_array().expect("tensors") {
        let name = t[0].as_str().expect("name");
        let (start, len) = (
            t[1].as_u64().expect("start") as usize,
            t[2].as_u64().expect("len") as usize,
        );
        let (_, info) = ckpt.info(name).expect("info");
        let host = if info.shape.is_empty() {
            ckpt.read(name).expect("read")
        } else {
            ckpt.read_narrow(name, 0, start, len).expect("narrow")
        };
        assert_eq!(
            sha256_hex(&host.bytes),
            t[3].as_str().expect("sha"),
            "{name}"
        );
    }
}

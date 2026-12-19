// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Triton launch convention: a kernel JIT-compiled by the Triton 3.8 of the
//! reference image, launched once by Triton and once from Rust. Runs inside
//! `vllm-2080ti:0.3.5-post8-vllm0.34.0` with a GPU.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use half::f16;
use serde_json::Value as Json;
use vllm_sys::cubin::{self, CubinModule, KernelArg};
use vllm_sys::triton::{TritonKernel, TritonMetadata};
use vllm_sys::{cuda, Device, Stream, Tensor};

struct Golden {
    dir: PathBuf,
    launch: Json,
}

impl Golden {
    fn generate(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("vllm-sys-triton-{tag}-{}", std::process::id()));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/triton_reference.py");
        let output = Command::new("python3")
            .arg(&script)
            .arg(&dir)
            .output()
            .expect("python3 of the reference image");
        assert!(
            output.status.success(),
            "{} failed:\n{}",
            script.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        let launch =
            serde_json::from_str(&fs::read_to_string(dir.join("launch.json")).unwrap()).unwrap();
        Self { dir, launch }
    }

    fn bytes(&self, name: &str) -> Vec<u8> {
        fs::read(self.dir.join(name)).unwrap()
    }

    fn metadata(&self) -> TritonMetadata {
        TritonMetadata::from_json(&fs::read_to_string(self.dir.join("k.json")).unwrap()).unwrap()
    }

    fn kernel(&self) -> TritonKernel {
        TritonKernel::load(0, &self.bytes("k.cubin"), self.metadata()).unwrap()
    }

    fn f32_tensor(&self, name: &str) -> Tensor {
        let v: Vec<f32> = self
            .bytes(name)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Tensor::from_slice(&v, &[v.len() as i64], Device::Cuda(0)).unwrap()
    }

    fn f16_tensor(&self, name: &str) -> Tensor {
        let v: Vec<f16> = self
            .bytes(name)
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]))
            .collect();
        Tensor::from_slice(&v, &[v.len() as i64], Device::Cuda(0)).unwrap()
    }

    fn scalars(&self) -> (i32, f32, f16, i64) {
        let l = &self.launch;
        (
            i32::try_from(l["n"].as_i64().unwrap()).unwrap(),
            l["alpha"].as_f64().unwrap() as f32,
            f16::from_f64(l["beta"].as_f64().unwrap()),
            l["shift"].as_i64().unwrap(),
        )
    }

    fn grid(&self) -> [u32; 3] {
        let g: Vec<u32> = self.launch["grid"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        [g[0], g[1], g[2]]
    }

    /// Input tensors x, y and the output tensor at its initial value.
    fn tensors(&self) -> [Tensor; 3] {
        [
            self.f32_tensor("x.bin"),
            self.f16_tensor("y.bin"),
            self.f32_tensor("initial.bin"),
        ]
    }

    /// The kernel arguments of the Python launch, without constexpr BLOCK.
    fn args<'a>(&self, [x, y, out]: &'a [Tensor; 3]) -> [KernelArg<'a>; 7] {
        let (n, alpha, beta, shift) = self.scalars();
        [
            KernelArg::Tensor(x),
            KernelArg::Tensor(y),
            KernelArg::Tensor(out),
            KernelArg::I32(n),
            KernelArg::F32(alpha),
            KernelArg::F16(beta),
            KernelArg::I64(shift),
        ]
    }

    /// Launches the kernel from Rust on the current stream and returns the
    /// bytes of the output tensor.
    fn launch_from_rust(&self, kernel: &TritonKernel) -> Vec<u8> {
        let tensors = self.tensors();
        kernel.launch(self.grid(), &self.args(&tensors)).unwrap();
        Stream::current(0).unwrap().synchronize().unwrap();
        f32_bytes(&tensors[2])
    }
}

fn f32_bytes(t: &Tensor) -> Vec<u8> {
    t.to_vec::<f32>()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

impl Drop for Golden {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn launch_matches_triton_bitwise() {
    let golden = Golden::generate("bitwise");
    let meta = golden.metadata();
    assert_eq!(meta.name, "k");
    assert_eq!(meta.triton_version, "3.8.0");
    assert_eq!((meta.arch, meta.num_ctas, meta.shared), (75, 1, 0));
    let kernel = golden.kernel();

    // Seven arguments without the constexpr BLOCK, then Triton's two scratch
    // pointers, as in the .param list of k.ptx.
    let sizes = kernel.function().param_sizes().unwrap();
    assert_eq!(sizes, [8, 8, 8, 4, 4, 2, 8, 8, 8]);
    let ptx = String::from_utf8(golden.bytes("k.ptx")).unwrap();
    assert_eq!(ptx.matches(".param ").count(), sizes.len());
    let attrs = kernel.function().attributes().unwrap();
    assert_eq!(attrs.binary_version, 75);
    assert!(attrs.max_threads_per_block >= 32 * meta.num_warps as i32);

    let want = golden.bytes("result.bin");
    let got = golden.launch_from_rust(&kernel);
    assert_eq!(got.len(), want.len());
    let first = got.iter().zip(&want).position(|(a, b)| a != b);
    assert!(first.is_none(), "first differing byte {first:?}");
    // The 24 elements past n kept their initial value (the mask worked).
    assert_eq!(&got[4000..], &golden.bytes("initial.bin")[4000..]);
}

#[test]
fn launch_uses_the_current_stream() {
    /// About 0.1 s on a 2080 Ti.
    const BUSY_CYCLES: i64 = 200_000_000;
    let golden = Golden::generate("stream");
    let kernel = golden.kernel();
    // Warm-up of the Triton kernel and the sleep kernel: with lazy module
    // loading, a first launch can wait for all work on the device.
    assert_eq!(golden.launch_from_rust(&kernel), golden.bytes("result.bin"));
    cuda::sleep(1).unwrap();
    cuda::synchronize(0).unwrap();

    let tensors = golden.tensors();
    let side = Stream::from_pool(0, 0).unwrap();
    {
        let _guard = side.guard().unwrap();
        cuda::sleep(BUSY_CYCLES).unwrap();
        kernel
            .launch(golden.grid(), &golden.args(&tensors))
            .unwrap();
    }
    assert!(!side.query().unwrap());
    // Read on the default stream without waiting: the kernel sits behind the
    // sleep on the side stream and has not written yet.
    assert_eq!(f32_bytes(&tensors[2]), golden.bytes("initial.bin"));
    side.synchronize().unwrap();
    assert_eq!(f32_bytes(&tensors[2]), golden.bytes("result.bin"));
}

#[test]
fn launch_checks_arguments_against_the_kernel() {
    let golden = Golden::generate("checks");
    let kernel = golden.kernel();
    let (n, alpha, beta, shift) = golden.scalars();
    let tensors = golden.tensors();
    let [x, y, out] = &tensors;
    let grid = golden.grid();

    let err = kernel
        .launch(grid, &[KernelArg::Tensor(x), KernelArg::Tensor(y)])
        .unwrap_err();
    assert!(
        err.to_string().contains("takes 9 parameters, got 4"),
        "{err}"
    );

    let err = kernel
        .launch(
            grid,
            &[
                KernelArg::Tensor(x),
                KernelArg::Tensor(y),
                KernelArg::Tensor(out),
                KernelArg::I64(i64::from(n)),
                KernelArg::F32(alpha),
                KernelArg::F16(beta),
                KernelArg::I64(shift),
            ],
        )
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("parameter 3 has 4 bytes, argument has 8"),
        "{err}"
    );

    let on_cpu = Tensor::from_slice(&[0.0f32; 4], &[4], Device::Cpu).unwrap();
    let err = kernel
        .launch(
            grid,
            &[
                KernelArg::Tensor(&on_cpu),
                KernelArg::Tensor(y),
                KernelArg::Tensor(out),
                KernelArg::I32(n),
                KernelArg::F32(alpha),
                KernelArg::F16(beta),
                KernelArg::I64(shift),
            ],
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("not on the kernel's CUDA device"),
        "{err}"
    );

    // An empty grid launches nothing, as in Triton.
    kernel.launch([0, 1, 1], &[]).unwrap();
}

#[test]
fn loader_refuses_ptx_truncated_cubins_and_foreign_metadata() {
    let golden = Golden::generate("refuse");
    let err = CubinModule::load(0, &golden.bytes("k.ptx")).unwrap_err();
    assert!(err.to_string().contains("not a 64-bit ELF cubin"), "{err}");

    let cubin = golden.bytes("k.cubin");
    let err = CubinModule::load(0, &cubin[..cubin.len() / 2]).unwrap_err();
    assert!(err.to_string().contains("truncated"), "{err}");

    let module = CubinModule::load(0, &cubin).unwrap();
    let err = module.function("no_such_kernel").unwrap_err();
    assert!(err.to_string().contains("CUDA_ERROR_NOT_FOUND"), "{err}");

    for (patch, message) in [
        (r#""arch": 75"#, "not sm_75"),
        (r#""num_ctas": 1"#, "thread-block clusters"),
        (r#""launch_pdl": false"#, "programmatic dependent launch"),
        (r#""profile_scratch_size": 0"#, "profile scratch"),
    ] {
        let text = fs::read_to_string(golden.dir.join("k.json")).unwrap();
        assert!(text.contains(patch), "{patch}");
        let replacement = match patch {
            r#""arch": 75"# => r#""arch": 80"#,
            r#""num_ctas": 1"# => r#""num_ctas": 2"#,
            r#""launch_pdl": false"# => r#""launch_pdl": true"#,
            _ => r#""profile_scratch_size": 64"#,
        };
        let meta = TritonMetadata::from_json(&text.replace(patch, replacement)).unwrap();
        let err = TritonKernel::load(0, &cubin, meta).unwrap_err();
        assert!(err.to_string().contains(message), "{patch}: {err}");
    }
}

#[test]
fn kernel_names_match_humming_and_resolve() {
    let golden = Golden::generate("names");
    let cubin = golden.bytes("k.cubin");
    let names = cubin::kernel_names(&cubin).unwrap();
    assert_eq!(
        names,
        common::humming_kernel_names(&golden.dir.join("k.cubin"))
    );
    assert_eq!(names, [golden.metadata().name.as_str()]);
    let module = CubinModule::load(0, &cubin).unwrap();
    module.function(&names[0]).unwrap();

    let err = cubin::kernel_names(&golden.bytes("k.ptx")).unwrap_err();
    assert!(err.to_string().contains("not a 64-bit ELF cubin"), "{err}");
    let err = cubin::kernel_names(&cubin[..cubin.len() / 2]).unwrap_err();
    assert!(err.to_string().contains("out of range"), "{err}");
}

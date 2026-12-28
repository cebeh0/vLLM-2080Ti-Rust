// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Dense NVFP4 layers of a checkpoint as the Humming GEMM reads them: the
//! weight loaders of the linear layers with ModelOpt's NVFP4 scheme
//! (`modelopt.py`) and `process_weights_after_loading` of
//! `HummingNvFp4LinearKernel`. The checkpoint has 4-bit codes (float4_e2m1,
//! two per byte), a float8_e4m3fn scale per 16 input channels and one float32
//! scale per tensor.

use vllm_loader::HostTensor;
use vllm_sys::{DType, Error, Result};

use crate::humming::{permute_group_scales, WeightRepack};
use crate::linear::Nvfp4Weight;
use crate::ops;
use crate::weights::{expect_shape, zero_rows, Source};

/// Input channels per group scale.
pub(crate) const GROUP: usize = 16;
/// `prepare_humming_linear_layer_config` pads the outputs to a multiple of
/// this,
const PAD_N: usize = 256;
/// and the inputs to a multiple of this, which the models' sizes are.
const PAD_K: usize = 128;

/// Rows of a checkpoint tensor that go into a layer: `(name, start, len)`.
pub(crate) type Rows<'a> = (&'a str, usize, usize);

/// The host bytes of an NVFP4 layer on this rank.
pub(crate) struct HostNvfp4 {
    /// uint8 `[N, K / 2]`.
    pub(crate) codes: HostTensor,
    /// float8_e4m3fn `[N, K / 16]`.
    pub(crate) scale: HostTensor,
    /// The largest `weight_scale_2` of the layer's parts.
    pub(crate) global: f32,
}

/// Checks the types and shapes of `h`, `n` outputs of `k` inputs.
fn check_nvfp4(name: &str, h: &HostNvfp4, n: usize, k: usize) -> Result<()> {
    if h.codes.dtype != DType::U8 || h.scale.dtype != DType::F8E4M3 {
        return Err(Error::new(format!(
            "{name}: {:?} codes and {:?} scales, expected uint8 and float8_e4m3fn",
            h.codes.dtype, h.scale.dtype
        )));
    }
    expect_shape(&format!("{name}.weight"), &h.codes, &[n, k / 2])?;
    expect_shape(&format!("{name}.weight_scale"), &h.scale, &[n, k / GROUP])
}

/// The global scale of a layer's parts (`KNvfp4Static.process`:
/// `weight_scale_2.max()`).
fn global_scale(src: &Source<'_>, names: &[&str]) -> Result<f32> {
    let mut largest = f32::NEG_INFINITY;
    for name in names {
        let name = format!("{name}.weight_scale_2");
        let host = src.read(&name)?;
        let value: [u8; 4] = match (host.dtype, host.bytes.as_slice().try_into()) {
            (DType::F32, Ok(bytes)) => bytes,
            _ => {
                return Err(Error::new(format!(
                    "{name}: {:?} {:?}, expected one float32",
                    host.dtype, host.shape
                )))
            }
        };
        largest = largest.max(f32::from_le_bytes(value));
    }
    Ok(largest)
}

/// The reference takes the reciprocal of the global scale twice on the way
/// to the kernel (`HummingNvFp4LinearKernel.process_weights_after_loading`
/// hands `1 / scale` to the compressed-tensors schema, which takes it
/// back), so some scales change in the last bit.
fn twice_inverted(scale: f32) -> f32 {
    1.0 / (1.0 / scale)
}

/// A layer from rows of its parts, all with `k` inputs.
pub(crate) fn read_rows(src: &Source<'_>, parts: &[Rows<'_>], k: usize) -> Result<HostNvfp4> {
    let take = |suffix: &str| -> Result<HostTensor> {
        let rows = parts
            .iter()
            .map(|&(name, start, len)| src.rows(&format!("{name}.{suffix}"), start, len))
            .collect::<Result<Vec<_>>>()?;
        HostTensor::cat_rows(&rows)
    };
    let names: Vec<&str> = parts.iter().map(|p| p.0).collect();
    let host = HostNvfp4 {
        codes: take("weight")?,
        scale: take("weight_scale")?,
        global: global_scale(src, &names)?,
    };
    let n = parts.iter().map(|p| p.2).sum();
    check_nvfp4(names[0], &host, n, k)?;
    Ok(host)
}

/// `h` with zero rows up to a multiple of [`PAD_N`]
/// (`check_and_pad_tensors`), transformed for the Humming dense GEMM.
fn to_humming(
    src: &Source<'_>,
    name: &str,
    h: HostNvfp4,
    repack: &WeightRepack,
) -> Result<Nvfp4Weight> {
    let (outputs, k) = (h.codes.shape[0], h.codes.shape[1] * 2);
    if k % PAD_K != 0 {
        return Err(Error::new(format!(
            "{name}: {k} inputs, which would need padding"
        )));
    }
    let n = outputs.next_multiple_of(PAD_N);
    let padded = |host: HostTensor| -> Result<HostTensor> {
        if n == outputs {
            return Ok(host);
        }
        let zeros = zero_rows(&host, n - outputs);
        HostTensor::cat_rows(&[host, zeros])
    };
    let (codes, scale) = (padded(h.codes)?, padded(h.scale)?);
    // The codes of a row as words: a view on int32.
    let words = src.raw(&HostTensor {
        dtype: DType::I32,
        shape: vec![1, n, k / 8],
        bytes: codes.bytes,
    })?;
    let to_i64 = |v: usize| i64::try_from(v).map_err(|_| Error::new("size out of range"));
    let weight = ops::view(&repack.repack(&words)?, &[to_i64(k / 16)?, to_i64(2 * n)?])?;
    Ok(Nvfp4Weight {
        weight,
        scale: src.raw(&HostTensor {
            dtype: DType::F8E4M3,
            shape: vec![k / GROUP, n],
            bytes: permute_group_scales(&scale.bytes, 1, n, k / GROUP, 1)?,
        })?,
        scale_2: src.raw(&HostTensor {
            dtype: DType::F32,
            shape: vec![1],
            bytes: twice_inverted(h.global).to_le_bytes().to_vec(),
        })?,
        shape_n: to_i64(n)?,
        shape_k: to_i64(k)?,
        outputs: to_i64(outputs)?,
    })
}

/// A column-parallel layer: `parts` of its rows, all with `k` inputs, one
/// below the other.
pub(crate) fn column(
    src: &Source<'_>,
    parts: &[Rows<'_>],
    k: usize,
    repack: &WeightRepack,
) -> Result<Nvfp4Weight> {
    let host = read_rows(src, parts, k)?;
    to_humming(src, parts[0].0, host, repack)
}

/// A row-parallel layer: `outputs` of this rank's part of `inputs`.
pub(crate) fn row(
    src: &Source<'_>,
    name: &str,
    outputs: usize,
    inputs: usize,
    repack: &WeightRepack,
) -> Result<Nvfp4Weight> {
    let host = HostNvfp4 {
        codes: src.sharded(&format!("{name}.weight"), 1)?,
        scale: src.sharded(&format!("{name}.weight_scale"), 1)?,
        global: global_scale(src, &[name])?,
    };
    let (_, k) = src.tp.shard(inputs)?;
    check_nvfp4(name, &host, outputs, k)?;
    to_humming(src, name, host, repack)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_global_scale_changes_as_in_the_reference() {
        // Layer 0 of the checkpoint: the attention's scale survives the two
        // divisions; some others do not.
        assert_eq!(twice_inverted(7.520_403e-5), 7.520_403e-5);
        let changed = (1..10_000)
            .map(|i| 1.0e-5 + i as f32 * 1.0e-9)
            .filter(|&s| twice_inverted(s) != s)
            .count();
        assert!(changed > 0);
    }
}

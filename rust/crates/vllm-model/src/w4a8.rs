// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Dense layers of a checkpoint with fractional INT4 weights as the kernels of
//! [`vllm_sys::w4a8`] read them: the weight loaders of `fractional_q4.py` and
//! `MuseW4A8LinearMethod._try_repack_custom`. A matrix is stored as 4-bit
//! codes, two per byte with the lower half first, and an FP16 scale and offset
//! for every 256 inputs: an entry is `(code + offset) * scale`.
//!
//! The reference negates the offsets while it loads them and again before it
//! repacks them, so the kernels get the checkpoint's.

use vllm_loader::HostTensor;
use vllm_sys::w4a8::PackedWeight;
use vllm_sys::{DType, Error, Result};

use crate::nvfp4::Rows;
use crate::quant::FRACTIONAL_GROUP_SIZE as GROUP;
use crate::weights::{expect_shape, Source};

/// The tensors a matrix `name` is stored in, with their types and the inputs
/// of a column.
pub(crate) const PARTS: [(&str, DType, usize); 3] = [
    ("weight_packed", DType::U8, 2),
    ("weight_scale", DType::F16, GROUP),
    ("weight_offset", DType::F16, GROUP),
];

/// The host bytes of a matrix on this rank, in the order of [`PARTS`].
pub(crate) type Host = [HostTensor; 3];

/// The three tensors of `name`, `n` outputs of `k` inputs, as `read` gives
/// them.
fn read(name: &str, n: usize, k: usize, read: impl Fn(&str) -> Result<HostTensor>) -> Result<Host> {
    if k % GROUP != 0 {
        return Err(Error::new(format!(
            "{name}: {k} inputs on a rank, no whole number of groups of {GROUP}"
        )));
    }
    let part = |i: usize| -> Result<HostTensor> {
        let (suffix, dtype, inputs) = PARTS[i];
        let host = read(suffix)?;
        expect_shape(&format!("{name}.{suffix}"), &host, &[n, k / inputs])?;
        if host.dtype != dtype {
            return Err(Error::new(format!(
                "{name}.{suffix}: {:?}, expected {dtype:?}",
                host.dtype
            )));
        }
        Ok(host)
    };
    Ok([part(0)?, part(1)?, part(2)?])
}

/// A layer from rows of its parts, all with `k` inputs.
pub(crate) fn read_rows(src: &Source<'_>, parts: &[Rows<'_>], k: usize) -> Result<Host> {
    let names: Vec<&str> = parts.iter().map(|p| p.0).collect();
    read(
        &names.join(", "),
        parts.iter().map(|p| p.2).sum(),
        k,
        |suffix| {
            let rows = (parts.iter())
                .map(|&(name, start, len)| src.rows(&format!("{name}.{suffix}"), start, len))
                .collect::<Result<Vec<_>>>()?;
            HostTensor::cat_rows(&rows)
        },
    )
}

fn repack(src: &Source<'_>, [packed, scale, offset]: Host) -> Result<PackedWeight> {
    PackedWeight::repack(&src.raw(&packed)?, &src.raw(&scale)?, &src.raw(&offset)?)
}

/// A column-parallel layer: `parts` of its rows, all with `k` inputs, one
/// below the other.
pub(crate) fn column(src: &Source<'_>, parts: &[Rows<'_>], k: usize) -> Result<PackedWeight> {
    repack(src, read_rows(src, parts, k)?)
}

/// A row-parallel layer: `outputs` of this rank's part of `inputs`.
pub(crate) fn row(
    src: &Source<'_>,
    name: &str,
    outputs: usize,
    inputs: usize,
) -> Result<PackedWeight> {
    let (_, k) = src.tp.shard(inputs)?;
    let host = read(name, outputs, k, |suffix| {
        src.sharded(&format!("{name}.{suffix}"), 1)
    })?;
    repack(src, host)
}

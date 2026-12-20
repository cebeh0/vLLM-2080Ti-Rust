// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `apply_top_k_top_p_triton` (`v1/sample/ops/topk_topp_triton.py`):
//! combined top-k and top-p masking of float32 logits in place. Rows with
//! top-p but no top-k take the split-row pipeline at batch sizes up to 64,
//! all others the single-program-per-row kernel.

use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{DType, Error, Result, Tensor};

use super::gumbel::rows_and_vocab;
use crate::ops;
use crate::runtime::{grid_dim, next_power_of_2, Runtime};

const TOPK_TOPP: &str = "vllm.v1.sample.ops.topk_topp_triton._topk_topp_kernel";
const TOPP_STATS: &str = "vllm.v1.sample.ops.topk_topp_triton._topp_sb_stats_kernel";
const TOPP_STEP: &str = "vllm.v1.sample.ops.topk_topp_triton._topp_sb_step_kernel";
const TOPP_MASK: &str = "vllm.v1.sample.ops.topk_topp_triton._topp_sb_mask_kernel";

/// `_topk_topp`'s CUDA tiles and warps.
const BLOCK_SIZE: i64 = 8192;
const BLOCK_SIZE_TRUNC: i64 = 4096;
const NUM_WARPS: u32 = 8;
const SPLIT_MAX_BATCH: i64 = 64;
const SPLIT_MAX_SPLITS: i64 = 32;
const SPLIT_FANOUT: i64 = 8;
const SPLIT_ROUNDS: i64 = 5;
const SPLIT_MIN_SLICE: i64 = 7168;
const SPLIT_STATS_BLOCK: i64 = 8192;
const SPLIT_STEP_BLOCK: i64 = 2048;
const SPLIT_MASK_BLOCK: i64 = 8192;
const MASK_VALUE: f64 = f64::NEG_INFINITY;

/// `_NORMAL_CDF_TO_SIGMA_TABLE`.
#[rustfmt::skip]
const NORMAL_CDF_TO_SIGMA_TABLE: [f64; 200] = [
    3.656, 3.650, 3.650, 3.650, 3.626, 3.626, 3.626, 3.514, 3.514, 3.503,
    3.503, 3.434, 3.434, 3.428, 3.428, 3.387, 3.380, 3.380, 3.376, 3.373,
    3.373, 3.356, 3.354, 3.354, 3.291, 3.249, 3.234, 3.214, 3.198, 3.198,
    3.185, 3.177, 3.177, 3.165, 3.164, 3.161, 3.138, 3.120, 3.115, 3.113,
    3.093, 3.066, 3.054, 3.043, 3.037, 3.023, 2.993, 2.991, 2.976, 2.970,
    2.952, 2.946, 2.932, 2.908, 2.902, 2.895, 2.886, 2.874, 2.861, 2.844,
    2.836, 2.810, 2.801, 2.790, 2.784, 2.779, 2.767, 2.757, 2.745, 2.733,
    2.723, 2.716, 2.693, 2.678, 2.671, 2.656, 2.649, 2.629, 2.611, 2.595,
    2.592, 2.585, 2.574, 2.550, 2.543, 2.534, 2.521, 2.518, 2.497, 2.485,
    2.468, 2.450, 2.441, 2.430, 2.412, 2.402, 2.389, 2.383, 2.377, 2.364,
    2.349, 2.338, 2.332, 2.319, 2.310, 2.301, 2.282, 2.274, 2.266, 2.250,
    2.242, 2.236, 2.226, 2.215, 2.207, 2.196, 2.179, 2.171, 2.162, 2.147,
    2.135, 2.121, 2.109, 2.095, 2.085, 2.073, 2.063, 2.045, 2.030, 2.016,
    2.003, 1.992, 1.983, 1.972, 1.960, 1.949, 1.940, 1.928, 1.912, 1.897,
    1.881, 1.869, 1.854, 1.838, 1.824, 1.807, 1.792, 1.779, 1.764, 1.751,
    1.739, 1.726, 1.711, 1.697, 1.685, 1.668, 1.652, 1.636, 1.622, 1.603,
    1.585, 1.568, 1.551, 1.534, 1.513, 1.499, 1.480, 1.464, 1.441, 1.422,
    1.394, 1.373, 1.347, 1.320, 1.296, 1.270, 1.246, 1.219, 1.190, 1.163,
    1.135, 1.104, 1.073, 1.041, 1.006, 0.969, 0.931, 0.894, 0.851, 0.806,
    0.757, 0.702, 0.643, 0.574, 0.498, 0.405, 0.288, 0.134, -0.110, -3.813,
];
/// `_PERCENTILE_TO_STD_TABLE`.
#[rustfmt::skip]
const PERCENTILE_TO_STD_TABLE: [f64; 200] = [
    2.576, 2.319, 2.178, 2.064, 1.968, 1.892, 1.819, 1.757, 1.708, 1.659,
    1.616, 1.568, 1.526, 1.492, 1.456, 1.420, 1.382, 1.342, 1.309, 1.280,
    1.249, 1.221, 1.193, 1.169, 1.145, 1.121, 1.095, 1.073, 1.050, 1.030,
    1.008, 0.987, 0.966, 0.945, 0.926, 0.910, 0.891, 0.871, 0.854, 0.837,
    0.819, 0.803, 0.784, 0.767, 0.753, 0.734, 0.719, 0.702, 0.690, 0.675,
    0.658, 0.640, 0.625, 0.609, 0.595, 0.578, 0.564, 0.550, 0.537, 0.521,
    0.509, 0.495, 0.481, 0.466, 0.453, 0.439, 0.424, 0.410, 0.397, 0.383,
    0.370, 0.356, 0.343, 0.330, 0.316, 0.302, 0.289, 0.274, 0.261, 0.247,
    0.235, 0.223, 0.209, 0.196, 0.184, 0.172, 0.159, 0.149, 0.137, 0.124,
    0.112, 0.100, 0.086, 0.074, 0.062, 0.050, 0.035, 0.023, 0.009, -0.003,
    -0.015, -0.027, -0.039, -0.052, -0.063, -0.074, -0.085, -0.097, -0.109, -0.122,
    -0.134, -0.147, -0.158, -0.171, -0.184, -0.196, -0.210, -0.223, -0.235, -0.248,
    -0.261, -0.275, -0.289, -0.302, -0.317, -0.328, -0.341, -0.353, -0.368, -0.382,
    -0.396, -0.410, -0.426, -0.439, -0.452, -0.465, -0.480, -0.493, -0.507, -0.521,
    -0.537, -0.551, -0.568, -0.582, -0.597, -0.614, -0.628, -0.643, -0.658, -0.673,
    -0.691, -0.706, -0.721, -0.738, -0.754, -0.769, -0.789, -0.808, -0.824, -0.838,
    -0.857, -0.877, -0.893, -0.912, -0.929, -0.947, -0.965, -0.983, -1.003, -1.027,
    -1.050, -1.070, -1.092, -1.117, -1.139, -1.162, -1.189, -1.216, -1.241, -1.272,
    -1.300, -1.330, -1.367, -1.404, -1.441, -1.485, -1.523, -1.564, -1.607, -1.658,
    -1.710, -1.778, -1.832, -1.901, -1.978, -2.068, -2.174, -2.325, -2.577, -3.813,
];

/// The per-device caches of the module (`_TRITON_BUFFER_CACHE`,
/// `_TRITON_TABLE_CACHE`, `_TRITON_SPLIT_CACHE`), owned by one sampler.
#[derive(Debug, Default)]
pub struct TopKTopPCache {
    buffer: Option<Tensor>,
    /// `(normal_cdf_to_sigma, percentile_to_std)`.
    tables: Option<(Tensor, Tensor)>,
    /// `(stats, parts)`.
    split: Option<(Tensor, Tensor)>,
}

fn options() -> TritonOptions {
    TritonOptions {
        num_warps: NUM_WARPS,
        ..TritonOptions::default()
    }
}

/// `_topp_split_count`.
fn split_count(batch_size: i64, vocab_size: i64, num_sm: i64) -> i64 {
    let mut splits = 1;
    while splits < SPLIT_MAX_SPLITS
        && (splits * 2 * batch_size <= num_sm || splits * 2 * SPLIT_MIN_SLICE <= vocab_size)
    {
        splits *= 2;
    }
    splits
}

fn float32_table(values: &[f64], rt: &Runtime) -> Result<Tensor> {
    // logits.new_tensor(list): Python floats rounded to float32.
    #[allow(clippy::cast_possible_truncation)]
    let v: Vec<f32> = values.iter().map(|&x| x as f32).collect();
    Tensor::from_slice(&v, &[v.len() as i64], rt.device())
}

/// `apply_top_k_top_p_triton(logits, k, p, has_topp_only_rows=...)` with
/// `mask_value=-inf`. `k` is int32 and `p` float32, one value per row. The
/// result may be `logits` itself (masked in place) or a contiguous copy.
pub fn apply_top_k_top_p(
    rt: &Runtime,
    cache: &mut TopKTopPCache,
    logits: &Tensor,
    k: Option<&Tensor>,
    p: Option<&Tensor>,
    has_topp_only_rows: bool,
) -> Result<Tensor> {
    // `apply_top_k_top_p` returns before the Triton path's checks.
    if k.is_none() && p.is_none() {
        return logits.shallow_clone();
    }
    if logits.dtype()? != DType::F32 {
        return Err(Error::new("top-k/top-p logits must be float32"));
    }
    let (batch_size, vocab_size) = rows_and_vocab(logits)?;
    if batch_size == 0 {
        return logits.shallow_clone();
    }
    // The kernels assume a contiguous vocabulary dimension.
    let logits = if logits.strides()?[1] == 1 {
        logits.shallow_clone()?
    } else {
        ops::contiguous(logits)?
    };
    let k = k.map(|k| ops::to_dtype(k, DType::I32)).transpose()?;
    let p = p.map(|p| ops::to_dtype(p, DType::F32)).transpose()?;
    let num_sm = rt.num_compute_units();
    let use_split = p.is_some() && batch_size <= SPLIT_MAX_BATCH;
    if let (true, None, Some(p)) = (use_split, &k, &p) {
        apply_topp_split(rt, cache, &logits, None, p, num_sm)?;
        return Ok(logits);
    }
    let num_programs = num_sm.min(batch_size);
    let buffer = match &cache.buffer {
        Some(b) if b.sizes()?[0] >= num_programs => b.shallow_clone()?,
        _ => {
            let size = next_power_of_2(num_programs).min(num_sm);
            let b = Tensor::empty(&[size, vocab_size], DType::F32, rt.device())?;
            cache.buffer = Some(b.shallow_clone()?);
            b
        }
    };
    let buffer = if buffer.sizes()?[0] > num_programs {
        ops::slice(&buffer, 0, None, Some(num_programs))?
    } else {
        buffer
    };
    if cache.tables.is_none() {
        cache.tables = Some((
            float32_table(&NORMAL_CDF_TO_SIGMA_TABLE, rt)?,
            float32_table(&PERCENTILE_TO_STD_TABLE, rt)?,
        ));
    }
    let (normal_cdf_to_sigma, percentile_to_std) = cache
        .tables
        .as_ref()
        .ok_or_else(|| Error::new("top-k/top-p tables missing"))?;
    rt.triton_with(
        TOPK_TOPP,
        [grid_dim(num_programs)?, 1, 1],
        &[
            TritonArg::Tensor(&logits),
            TritonArg::Int(logits.strides()?[0]),
            TritonArg::Tensor(&buffer),
            TritonArg::Tensor(percentile_to_std),
            TritonArg::Tensor(normal_cdf_to_sigma),
            TritonArg::Tensor(k.as_ref().unwrap_or(&logits)),
            TritonArg::Tensor(p.as_ref().unwrap_or(&logits)),
            TritonArg::Int(batch_size),
            TritonArg::Int(vocab_size),
            TritonArg::Float(MASK_VALUE),
            TritonArg::Int(BLOCK_SIZE),
            TritonArg::Int(BLOCK_SIZE_TRUNC),
            TritonArg::Bool(k.is_some()),
            TritonArg::Bool(p.is_some()),
            TritonArg::Bool(use_split),
        ],
        options(),
    )?;
    if let (true, true, Some(p)) = (use_split, has_topp_only_rows, &p) {
        apply_topp_split(rt, cache, &logits, k.as_ref(), p, num_sm)?;
    }
    Ok(logits)
}

/// `_apply_topp_split`: the split-row top-p pipeline, in place. Rows with
/// an active top-k (`k < vocab_size`) or `p >= 1` are skipped.
fn apply_topp_split(
    rt: &Runtime,
    cache: &mut TopKTopPCache,
    logits: &Tensor,
    k: Option<&Tensor>,
    p: &Tensor,
    num_sm: i64,
) -> Result<()> {
    if cache.split.is_none() {
        let stats = Tensor::empty(
            &[SPLIT_MAX_BATCH * SPLIT_MAX_SPLITS, 4],
            DType::F32,
            rt.device(),
        )?;
        let parts = Tensor::empty(
            &[
                SPLIT_MAX_BATCH,
                SPLIT_ROUNDS,
                SPLIT_MAX_SPLITS,
                SPLIT_FANOUT,
                3,
            ],
            DType::F32,
            rt.device(),
        )?;
        cache.split = Some((stats, parts));
    }
    let (stats, parts) = cache
        .split
        .as_ref()
        .ok_or_else(|| Error::new("top-p workspace missing"))?;
    let (batch_size, vocab_size) = rows_and_vocab(logits)?;
    let splits = split_count(batch_size, vocab_size, num_sm);
    let grid = [grid_dim(batch_size * splits)?, 1, 1];
    let k_arg = TritonArg::Tensor(k.unwrap_or(logits));
    let stride = logits.strides()?[0];
    rt.triton_with(
        TOPP_STATS,
        grid,
        &[
            TritonArg::Tensor(logits),
            TritonArg::Int(stride),
            TritonArg::Tensor(stats),
            k_arg,
            TritonArg::Tensor(p),
            TritonArg::Bool(k.is_some()),
            TritonArg::Int(vocab_size),
            TritonArg::Int(splits),
            TritonArg::Int(SPLIT_STATS_BLOCK),
        ],
        options(),
    )?;
    for round in 0..SPLIT_ROUNDS {
        rt.triton_with(
            TOPP_STEP,
            grid,
            &[
                TritonArg::Tensor(logits),
                TritonArg::Int(stride),
                TritonArg::Tensor(stats),
                TritonArg::Tensor(parts),
                k_arg,
                TritonArg::Tensor(p),
                TritonArg::Int(round),
                TritonArg::Bool(k.is_some()),
                TritonArg::Int(splits),
                TritonArg::Int(SPLIT_FANOUT),
                TritonArg::Int(SPLIT_ROUNDS),
                TritonArg::Int(vocab_size),
                TritonArg::Int(SPLIT_STEP_BLOCK),
            ],
            options(),
        )?;
    }
    rt.triton_with(
        TOPP_MASK,
        grid,
        &[
            TritonArg::Tensor(logits),
            TritonArg::Int(stride),
            TritonArg::Tensor(stats),
            TritonArg::Tensor(parts),
            k_arg,
            TritonArg::Tensor(p),
            TritonArg::Bool(k.is_some()),
            TritonArg::Float(MASK_VALUE),
            TritonArg::Int(splits),
            TritonArg::Int(SPLIT_FANOUT),
            TritonArg::Int(SPLIT_ROUNDS),
            TritonArg::Int(vocab_size),
            TritonArg::Int(SPLIT_MASK_BLOCK),
        ],
        options(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_route_splits_a_row_into_32() {
        // 68 SMs (RTX 2080 Ti), vocabulary 248320.
        assert_eq!(split_count(1, 248_320, 68), 32);
        assert_eq!(split_count(64, 248_320, 68), 32);
        assert_eq!(split_count(64, 7168, 68), 1);
        assert_eq!(split_count(8, 14_336, 68), 8);
    }
}

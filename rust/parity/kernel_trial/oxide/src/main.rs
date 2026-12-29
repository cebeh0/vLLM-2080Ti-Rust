// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The trial of Phase 9, building block 3, in Rust with cuda-oxide: the same
//! algorithm as `../few_rows.cu`, which explains it. An FP16 matrix product for
//! few rows that reads every weight once and adds up in FP32:
//!
//!   y[r][m] = sum over k of w[m][k] * x[r][k]     r < rows <= 8 * TILES

#![feature(f16)]

use cuda_device::vector::U32x4;
use cuda_device::wmma::mma_m16n8k8_f32_f16;
use cuda_device::{SharedArray, kernel, thread};

/// Inputs per lane group and load.
const CHUNK: usize = 32;
/// Chunks per step.
const UNROLL: usize = 4;
const LANES: usize = 32;
/// What a lane loads at once: 16 bytes, 8 values.
const UNIT: usize = 8;
const STEP_UNITS: usize = UNROLL * CHUNK / UNIT;

/// What a lane reads for one step.
#[derive(Clone, Copy)]
struct Step<const TILES: usize> {
    upper: [[u32; 4]; UNROLL],
    lower: [[u32; 4]; UNROLL],
    x: [[[u32; 4]; UNROLL]; TILES],
}

/// Where a lane reads.
#[derive(Clone, Copy)]
struct Source<const TILES: usize> {
    upper: *const U32x4,
    lower: *const U32x4,
    x: [*const U32x4; TILES],
    used: [bool; TILES],
}

/// # Safety
///
/// The step at `at` has to lie within the matrices.
#[inline(always)]
unsafe fn load<const TILES: usize>(source: &Source<TILES>, at: usize) -> Step<TILES> {
    let mut step = Step {
        upper: [[0; 4]; UNROLL],
        lower: [[0; 4]; UNROLL],
        x: [[[0; 4]; UNROLL]; TILES],
    };
    for u in 0..UNROLL {
        // SAFETY: the caller's promise.
        unsafe {
            step.upper[u] = (*source.upper.add(at + 4 * u)).0;
            step.lower[u] = (*source.lower.add(at + 4 * u)).0;
        }
        for t in 0..TILES {
            if source.used[t] {
                // SAFETY: the caller's promise, and row 8 * t + i exists.
                step.x[t][u] = unsafe { (*source.x[t].add(at + 4 * u)).0 };
            }
        }
    }
    step
}

/// Adds the product of one instruction for all four values of a unit.
///
/// # Safety
///
/// Every lane of the warp has to come here together.
#[inline(always)]
unsafe fn multiply(sums: &mut [f32; 4], upper: [u32; 4], lower: [u32; 4], x: [u32; 4]) {
    for q in 0..4 {
        // SAFETY: the caller's promise; these cards are sm_75.
        *sums = unsafe { mma_m16n8k8_f32_f16(*sums, [upper[q], lower[q]], x[q]) };
    }
}

/// The product. A block makes 16 outputs, `parts` is its shared memory for the
/// sums of its warps.
///
/// # Safety
///
/// `w` holds `m * k` values, `x` `rows * k` and `y` has room for `rows * m`, all
/// 16-byte aligned; `m` is a multiple of 16 and `k` of 128. The launch has
/// `m / 16` blocks of `WARPS` warps.
#[inline(always)]
unsafe fn few_rows<const TILES: usize, const WARPS: usize>(
    parts: *mut [[[f32; 4]; TILES]; LANES],
    w: *const u16,
    x: *const u16,
    y: *mut u16,
    m: usize,
    k: usize,
    rows: usize,
) {
    let thread = thread::threadIdx_x() as usize;
    let (lane, warp) = (thread % LANES, thread / LANES);
    let (i, j) = (lane / 4, lane % 4);
    let first = 16 * thread::blockIdx_x() as usize;

    let row_units = k / UNIT;
    // SAFETY: the block's outputs and the used rows lie within the matrices.
    let mut source = unsafe {
        let upper = w.cast::<U32x4>().add((first + i) * row_units + j);
        Source::<TILES> {
            upper,
            lower: upper.add(8 * row_units),
            x: [x.cast::<U32x4>(); TILES],
            used: [false; TILES],
        }
    };
    for t in 0..TILES {
        source.x[t] = source.x[t].wrapping_add((8 * t + i) * row_units + j);
        source.used[t] = 8 * t + i < rows;
    }

    let mut sums = [[0.0_f32; 4]; TILES];
    let mut at = warp * STEP_UNITS;
    if at < row_units {
        // SAFETY: `at` is a step of the inputs.
        let mut next = unsafe { load(&source, at) };
        loop {
            let now = next;
            at += WARPS * STEP_UNITS;
            let more = at < row_units;
            if more {
                // The next inputs are on their way while these are multiplied.
                // SAFETY: as above.
                next = unsafe { load(&source, at) };
            }
            for u in 0..UNROLL {
                for t in 0..TILES {
                    // SAFETY: `at` depends on the warp alone.
                    unsafe { multiply(&mut sums[t], now.upper[u], now.lower[u], now.x[t][u]) };
                }
            }
            if !more {
                break;
            }
        }
    }

    // The first warp adds up the sums of all.
    // SAFETY: every lane writes its own place, and reads behind the barrier.
    unsafe { (*parts.add(warp))[lane] = sums };
    thread::sync_threads();
    if warp != 0 {
        return;
    }
    for t in 0..TILES {
        for c in 0..4 {
            let row = 8 * t + 2 * j + c % 2;
            if row < rows {
                // SAFETY: as above.
                let mut sum = unsafe { (*parts)[lane][t][c] };
                for p in 1..WARPS {
                    // SAFETY: as above.
                    sum += unsafe { (*parts.add(p))[lane][t][c] };
                }
                let out = first + i + 8 * (c / 2);
                // SAFETY: `row < rows` and `out < m`, and no other lane has them.
                unsafe { *y.add(row * m + out) = (sum as f16).to_bits() };
            }
        }
    }
}

macro_rules! few_rows_kernel {
    ($name:ident, $tiles:literal, $warps:literal) => {
        /// [`few_rows`] with its number of row tiles and warps.
        ///
        /// # Safety
        ///
        /// As [`few_rows`].
        #[kernel]
        pub unsafe fn $name(w: *const u16, x: *const u16, y: *mut u16, m: i32, k: i32, rows: i32) {
            static mut PARTS: SharedArray<[[[f32; 4]; $tiles]; LANES], $warps> =
                SharedArray::UNINIT;
            // SAFETY: the caller's promise.
            unsafe {
                few_rows::<$tiles, $warps>(
                    (&raw mut PARTS).cast(),
                    w,
                    x,
                    y,
                    m as usize,
                    k as usize,
                    rows as usize,
                );
            }
        }
    };
}

few_rows_kernel!(few_rows_1x2, 1, 2);
few_rows_kernel!(few_rows_1x4, 1, 4);
few_rows_kernel!(few_rows_1x8, 1, 8);
few_rows_kernel!(few_rows_2x2, 2, 2);
few_rows_kernel!(few_rows_2x4, 2, 4);
few_rows_kernel!(few_rows_2x8, 2, 8);

fn main() {}

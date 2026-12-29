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

/// A loop of four turns, written out. There is no `#pragma unroll` here, and a
/// step that is read in a loop ends up on the stack, which is slow.
macro_rules! four_times {
    ($i:ident, $body:block) => {{
        {
            const $i: usize = 0;
            $body
        }
        {
            const $i: usize = 1;
            $body
        }
        {
            const $i: usize = 2;
            $body
        }
        {
            const $i: usize = 3;
            $body
        }
    }};
}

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
    /// The lane's row in a tile, and how many rows there are. An array that
    /// says which tiles have the row would end up on the stack.
    row: usize,
    rows: usize,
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
    // SAFETY: the caller's promise.
    unsafe {
        four_times!(U, {
            step.upper[U] = (*source.upper.add(at + 4 * U)).0;
            step.lower[U] = (*source.lower.add(at + 4 * U)).0;
        });
        for t in 0..TILES {
            // Whether the lane's row in this tile exists.
            if 8 * t + source.row < source.rows {
                four_times!(U, {
                    step.x[t][U] = (*source.x[t].add(at + 4 * U)).0;
                });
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
    // SAFETY: the caller's promise; these cards are sm_75.
    unsafe {
        four_times!(Q, {
            *sums = mma_m16n8k8_f32_f16(*sums, [upper[Q], lower[Q]], x[Q]);
        });
    }
}

/// Adds the products of a step.
///
/// # Safety
///
/// As [`multiply`].
#[inline(always)]
unsafe fn add_step<const TILES: usize>(sums: &mut [[f32; 4]; TILES], step: &Step<TILES>) {
    // SAFETY: the caller's promise.
    unsafe {
        four_times!(U, {
            for t in 0..TILES {
                multiply(&mut sums[t], step.upper[U], step.lower[U], step.x[t][U]);
            }
        });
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
            row: i,
            rows,
        }
    };
    for t in 0..TILES {
        source.x[t] = source.x[t].wrapping_add((8 * t + i) * row_units + j);
    }

    // The next inputs are on their way while a step is multiplied. The loop has
    // two of these turns, with the steps in swapped roles: a copy of the next
    // step into the current one would wait for its loads. nvcc finds that by
    // itself, this compiler does not.
    let mut sums = [[0.0_f32; 4]; TILES];
    let mut at = warp * STEP_UNITS;
    if at < row_units {
        // SAFETY: every step that is loaded lies within the inputs, and `at`
        // depends on the warp alone.
        unsafe {
            let mut even = load(&source, at);
            loop {
                at += WARPS * STEP_UNITS;
                if at >= row_units {
                    add_step(&mut sums, &even);
                    break;
                }
                let odd = load(&source, at);
                add_step(&mut sums, &even);
                at += WARPS * STEP_UNITS;
                if at >= row_units {
                    add_step(&mut sums, &odd);
                    break;
                }
                even = load(&source, at);
                add_step(&mut sums, &odd);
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

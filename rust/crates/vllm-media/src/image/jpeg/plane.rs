// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The samples of a component, at the size it is stored in. Follows
//! `jdcoefct.c` (with its block smoothing), `jdsample.c` and `jdmainct.c` of
//! libjpeg-turbo 3.2.0 (IJG license and BSD-3-Clause; Thomas G. Lane,
//! D. R. Commander and others).

use super::markers::{Component, Frame, Step, Stop};
use super::transform::inverse;

/// The first coefficients in the order of the file, as places in a block.
const KNOWN: [usize; 10] = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24];

/// How exact those coefficients are after the last scan and before it: the
/// number of bits that are missing, or -1 if there is nothing yet.
#[derive(Clone, Copy, Debug)]
pub(super) struct Accuracy {
    pub(super) now: [i32; 64],
    pub(super) before: [i32; 64],
}

/// How a component gets the size of the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Enlarge {
    Repeat(usize, usize),
    /// Triangle filters across, down, and both ways.
    Across,
    Down,
    Both,
}

#[derive(Debug)]
pub(super) struct Plane {
    /// Blocks with samples of the picture; the arrays go on up to whole MCUs.
    pub(super) blocks_wide: usize,
    pub(super) blocks_high: usize,
    stride: usize,
    v: usize,
    /// Samples of the picture.
    width: usize,
    height: usize,
    enlarge: Enlarge,
    pub(super) quant: Option<Box<[u16; 64]>>,
    /// Coefficients, if there is more than one scan.
    pub(super) blocks: Vec<[i16; 64]>,
    pub(super) accuracy: Accuracy,
    samples: Vec<u8>,
}

impl Plane {
    pub(super) fn new(frame: &Frame, component: &Component, scans: bool) -> Step<Self> {
        let (max_h, max_v) = frame.largest();
        let Component { h, v, .. } = *component;
        let (blocks_wide, blocks_high) = (
            (frame.width * h).div_ceil(8 * max_h),
            (frame.height * v).div_ceil(8 * max_v),
        );
        let width = (frame.width * h).div_ceil(max_h);
        let fancy = width > 2;
        // `jinit_upsampler`
        let enlarge = if h == max_h && v == max_v {
            Enlarge::Repeat(1, 1)
        } else if 2 * h == max_h && v == max_v && fancy {
            Enlarge::Across
        } else if h == max_h && 2 * v == max_v {
            Enlarge::Down
        } else if 2 * h == max_h && 2 * v == max_v && fancy {
            Enlarge::Both
        } else if max_h % h == 0 && max_v % v == 0 {
            Enlarge::Repeat(max_h / h, max_v / v)
        } else {
            return Err(Stop::Broken);
        };
        let stride = blocks_wide.next_multiple_of(h);
        let rows = blocks_high.next_multiple_of(v);
        Ok(Self {
            blocks_wide,
            blocks_high,
            stride,
            v,
            width,
            height: (frame.height * v).div_ceil(max_v),
            enlarge,
            quant: None,
            blocks: vec![[0; 64]; if scans { stride * rows } else { 0 }],
            accuracy: Accuracy {
                now: [-1; 64],
                before: [-1; 64],
            },
            samples: vec![0; 64 * stride * rows],
        })
    }

    /// Whether rows are only complete with the ones below.
    pub(super) fn looks_below(&self) -> bool {
        matches!(self.enlarge, Enlarge::Down | Enlarge::Both)
    }

    pub(super) fn block(&mut self, (x, y): (usize, usize)) -> &mut [i16; 64] {
        &mut self.blocks[y * self.stride + x]
    }

    /// Makes samples of a block.
    pub(super) fn put(&mut self, (x, y): (usize, usize), block: &[i16; 64]) {
        const NONE: [u16; 64] = [0; 64];
        let quant = self.quant.as_deref().unwrap_or(&NONE);
        let stride = 8 * self.stride;
        let rows = self.samples[y * 8 * stride..].chunks_mut(stride);
        for (row, samples) in rows.zip(inverse(block, quant)) {
            row[8 * x..8 * x + 8].copy_from_slice(&samples);
        }
    }

    /// Makes samples of all the blocks.
    pub(super) fn finish(&mut self) {
        for y in 0..self.blocks_high {
            for x in 0..self.blocks_wide {
                let block = *self.block((x, y));
                self.put((x, y), &block);
            }
        }
    }

    /// `smoothing_ok`: `None` if this component is an obstacle for all of
    /// them, else whether there is anything to improve.
    pub(super) fn can_be_smoothed(&self) -> Option<bool> {
        let quant = self.quant.as_deref()?;
        if KNOWN.iter().any(|&at| quant[at] == 0) || self.accuracy.now[0] < 0 {
            return None;
        }
        Some(self.accuracy.now[1..10].iter().any(|&bits| bits != 0))
    }

    /// `decompress_smooth_data`: guesses coefficients that are missing from
    /// the brightness of the blocks around. `good`: the last row of MCUs that
    /// has all the data of the last scan.
    pub(super) fn finish_smoothly(&mut self, mcu_rows: usize, good: usize) {
        let Some(quant) = self.quant.clone() else {
            return self.finish();
        };
        let stride = self.stride;
        for mcu_row in 0..mcu_rows {
            let rows = match self.blocks_high % self.v {
                rest if mcu_row + 1 == mcu_rows && rest > 0 => rest,
                _ => self.v,
            };
            let accuracy = if mcu_row > good {
                self.accuracy.before
            } else {
                self.accuracy.now
            };
            let only_dc = accuracy[1..10].iter().all(|&bits| bits == -1);
            for row in 0..rows {
                let y = mcu_row * self.v + row;
                // The reference counts rows like this, which is not `y` in
                // the last MCUs.
                let (at, count) = (mcu_row * rows + row, mcu_rows * rows);
                let above = if at > 0 { y - 1 } else { y };
                let above2 = if at > 1 { y - 2 } else { above };
                let below = if at + 1 < count { y + 1 } else { y };
                let below2 = if at + 2 < count { y + 2 } else { below };
                for x in 0..self.blocks_wide {
                    let last = self.blocks_wide - 1;
                    let columns = [
                        x.saturating_sub(2),
                        x.saturating_sub(1),
                        x,
                        (x + 1).min(last),
                        (x + 2).min(last),
                    ];
                    let around = [above2, above, y, below, below2]
                        .map(|y| columns.map(|x| i64::from(self.blocks[y * stride + x][0])));
                    let mut block = self.blocks[y * stride + x];
                    improve(&mut block, &around, &quant, &accuracy, only_dc);
                    self.put((x, y), &block);
                }
            }
        }
    }

    /// One row of the picture. `out` has room for `width` samples of it.
    pub(super) fn row(&self, y: usize, out: &mut [u8]) {
        let stride = 8 * self.stride;
        let row = |y: usize| &self.samples[y * stride..y * stride + self.width];
        // The nearer row and the one on the other side
        let near = y / 2;
        let far = match y % 2 {
            0 => near.saturating_sub(1),
            _ => (near + 1).min(self.height - 1),
        };
        match self.enlarge {
            Enlarge::Repeat(1, v) => out.copy_from_slice(&row(y / v)[..out.len()]),
            Enlarge::Repeat(h, v) => {
                for (out, &value) in out.chunks_mut(h).zip(row(y / v)) {
                    out.fill(value);
                }
            }
            Enlarge::Across => {
                let row = row(y);
                spread(out, |x| u32::from(row[x]), self.width, [1, 2], 2);
            }
            Enlarge::Down => {
                let bias = 1 + y as u32 % 2;
                for ((out, &a), &b) in out.iter_mut().zip(row(near)).zip(row(far)) {
                    *out = ((3 * u32::from(a) + u32::from(b) + bias) >> 2) as u8;
                }
            }
            Enlarge::Both => {
                let (near, far) = (row(near), row(far));
                let sum = |x: usize| 3 * u32::from(near[x]) + u32::from(far[x]);
                spread(out, sum, self.width, [8, 7], 4);
            }
        }
    }
}

/// Twice as many samples: 3 parts of the nearer and 1 part of the other one.
/// `bias`: what is added on the left and on the right.
fn spread(out: &mut [u8], at: impl Fn(usize) -> u32, count: usize, bias: [u32; 2], shift: u32) {
    let last = count - 1;
    for (x, out) in out.chunks_mut(2).enumerate() {
        let value = 3 * at(x);
        let left = value + at(x.saturating_sub(1));
        let right = value + at((x + 1).min(last));
        out[0] = ((left + bias[0]) >> shift) as u8;
        if let Some(out) = out.get_mut(1) {
            *out = ((right + bias[1]) >> shift) as u8;
        }
    }
}

/// The guesses for one block out of the 5 x 5 blocks around it.
fn improve(
    block: &mut [i16; 64],
    around: &[[i64; 5]; 5],
    quant: &[u16; 64],
    accuracy: &[i32; 64],
    only_dc: bool,
) {
    type Weights = [[i64; 5]; 5];
    /// With the brightness as the only thing known; the last one is for the
    /// brightness itself.
    const ONLY_DC: [Weights; 10] = [
        [
            [-2, -6, -8, -6, -2],
            [-6, 6, 42, 6, -6],
            [-8, 42, 152, 42, -8],
            [-6, 6, 42, 6, -6],
            [-2, -6, -8, -6, -2],
        ],
        [
            [-1, -1, 0, 1, 1],
            [-3, 13, 0, -13, 3],
            [-3, 38, 0, -38, 3],
            [-3, 13, 0, -13, 3],
            [-1, -1, 0, 1, 1],
        ],
        [
            [-1, -3, -3, -3, -1],
            [-1, 13, 38, 13, -1],
            [0, 0, 0, 0, 0],
            [1, -13, -38, -13, 1],
            [1, 3, 3, 3, 1],
        ],
        [
            [0, 0, 1, 0, 0],
            [0, 2, 7, 2, 0],
            [0, -5, -14, -5, 0],
            [0, 2, 7, 2, 0],
            [0, 0, 1, 0, 0],
        ],
        [
            [-1, 0, 0, 0, 1],
            [0, 9, 0, -9, 0],
            [0, 0, 0, 0, 0],
            [0, -9, 0, 9, 0],
            [1, 0, 0, 0, -1],
        ],
        [
            [0, 0, 0, 0, 0],
            [0, 2, -5, 2, 0],
            [1, 7, -14, 7, 1],
            [0, 2, -5, 2, 0],
            [0, 0, 0, 0, 0],
        ],
        [
            [0, 0, 0, 0, 0],
            [0, 1, 0, -1, 0],
            [0, 2, 0, -2, 0],
            [0, 1, 0, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        [
            [0, 0, 0, 0, 0],
            [0, 1, -3, 1, 0],
            [0, 0, 0, 0, 0],
            [0, -1, 3, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        [
            [0, 0, 0, 0, 0],
            [0, 1, 0, -1, 0],
            [0, -3, 0, 3, 0],
            [0, 1, 0, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        [
            [0, 0, 0, 0, 0],
            [0, 1, 2, 1, 0],
            [0, 0, 0, 0, 0],
            [0, -1, -2, -1, 0],
            [0, 0, 0, 0, 0],
        ],
    ];
    /// If more is known; not for the brightness.
    const MORE: [Weights; 5] = [
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [-7, 50, 0, -50, 7],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        [
            [0, 0, -7, 0, 0],
            [0, 0, 50, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, -50, 0, 0],
            [0, 0, 7, 0, 0],
        ],
        [
            [0, 0, -1, 0, 0],
            [0, 0, 13, 0, 0],
            [0, 0, -24, 0, 0],
            [0, 0, 13, 0, 0],
            [0, 0, -1, 0, 0],
        ],
        [
            [0, -1, 0, 1, 0],
            [-1, 10, 0, -10, 1],
            [0, 0, 0, 0, 0],
            [1, -10, 0, 10, -1],
            [0, 1, 0, -1, 0],
        ],
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [-1, 13, -24, 13, -1],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
    ];
    let guess = |weights: &Weights, at: usize, missing: i32| {
        let pairs = weights.iter().flatten().zip(around.iter().flatten());
        let sum: i64 = pairs.map(|(weight, value)| weight * value).sum();
        let sum = sum * i64::from(quant[0]);
        let by = i64::from(quant[at]);
        let mut size = ((by << 7) + sum.abs()) / (by << 8);
        if missing > 0 {
            size = size.min((1 << missing) - 1);
        }
        (if sum < 0 { -size } else { size }) as i16
    };
    let weights = if only_dc { &ONLY_DC[1..] } else { &MORE[..] };
    for (i, weights) in (1..).zip(weights) {
        let at = KNOWN[i];
        if accuracy[i] != 0 && block[at] == 0 {
            block[at] = guess(weights, at, accuracy[i]);
        }
    }
    if only_dc {
        block[0] = guess(&ONLY_DC[0], 0, 0);
    }
}

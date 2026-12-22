// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What a block of a lossy WebP picture is made of: a guess from the pixels
//! around it, and the difference to it. Follows `dec.c`, `dec_sse2.c` and
//! the block buffer of `frame_dec.c` in libwebp 1.6.0 (BSD 3-clause license,
//! Copyright 2010 Google Inc.).

/// From one row of a [`Block`] to the next.
const STRIDE: usize = 32;

/// Where the three planes of a macroblock are in [`Block`].
pub(super) const LUMA: usize = STRIDE + 8;
pub(super) const CHROMA: [usize; 2] = [LUMA + 17 * STRIDE, LUMA + 17 * STRIDE + 16];

/// Modes of whole macroblocks are also the first modes of 4x4 blocks.
pub(super) const DC: u8 = 0;
pub(super) const TRUE_MOTION: u8 = 1;
pub(super) const VERTICAL: u8 = 2;
pub(super) const HORIZONTAL: u8 = 3;

/// One macroblock with the pixels around it: one column to the left, one row
/// above, and four pixels above to the right.
pub(super) struct Block {
    pixels: [u8; STRIDE * 26],
}

impl Block {
    pub(super) fn new() -> Self {
        Self {
            pixels: [0; STRIDE * 26],
        }
    }

    /// The pixels outside of the picture, for the first macroblock of a row.
    pub(super) fn start_row(&mut self, first: bool) {
        for (at, side) in [(LUMA, 16), (CHROMA[0], 8), (CHROMA[1], 8)] {
            for y in 0..side {
                self.pixels[at + y * STRIDE - 1] = 129;
            }
            if first {
                let more = if side == 16 { 4 } else { 0 };
                self.pixels[at - STRIDE - 1..at - STRIDE + side + more].fill(127);
            } else {
                self.pixels[at - STRIDE - 1] = 129;
            }
        }
    }

    /// The right column becomes the left one of the next macroblock.
    pub(super) fn step(&mut self) {
        for (at, side) in [(LUMA, 16), (CHROMA[0], 8), (CHROMA[1], 8)] {
            for y in 0..=side {
                let row = at + y * STRIDE - STRIDE;
                self.pixels[row - 1] = self.pixels[row + side - 1];
            }
        }
    }

    /// The pixels above.
    pub(super) fn set_above(&mut self, at: usize, pixels: &[u8]) {
        self.pixels[at - STRIDE..][..pixels.len()].copy_from_slice(pixels);
    }

    /// The four pixels above to the right also stand for those that are not
    /// decoded yet when a 4x4 block below needs them.
    pub(super) fn repeat_above_right(&mut self) {
        let from = LUMA + 16 - STRIDE;
        for y in [4, 8, 12] {
            self.pixels.copy_within(from..from + 4, from + y * STRIDE);
        }
    }

    /// Where a pixel of a plane is.
    pub(super) fn place(plane: usize, y: usize, x: usize) -> usize {
        plane + y * STRIDE + x
    }

    pub(super) fn row(&self, at: usize, y: usize, width: usize) -> &[u8] {
        &self.pixels[at + y * STRIDE..][..width]
    }

    fn fill(&mut self, at: usize, side: usize, value: u8) {
        for y in 0..side {
            self.pixels[at + y * STRIDE..][..side].fill(value);
        }
    }

    /// A guess for a square with `side` pixels, which is 8 or 16. `left` and
    /// `above` say whether the picture has pixels there.
    pub(super) fn guess(&mut self, at: usize, side: usize, mode: u8, left: bool, above: bool) {
        match mode {
            TRUE_MOTION => self.true_motion(at, side),
            VERTICAL => {
                for y in 0..side {
                    let row = at + y * STRIDE;
                    self.pixels
                        .copy_within(at - STRIDE..at - STRIDE + side, row);
                }
            }
            HORIZONTAL => {
                for y in 0..side {
                    let row = &mut self.pixels[at + y * STRIDE - 1..][..=side];
                    row.fill(row[0]);
                }
            }
            _ => {
                let sum = |on: bool, first: usize, step: usize| -> usize {
                    let sum = (0..side).map(|i| usize::from(self.pixels[first + i * step]));
                    if on {
                        sum.sum()
                    } else {
                        0
                    }
                };
                let total = sum(above, at - STRIDE, 1) + sum(left, at - 1, STRIDE);
                let value = match usize::from(left) + usize::from(above) {
                    0 => 128,
                    known => (total + side * known / 2) / (side * known),
                };
                self.fill(at, side, value as u8);
            }
        }
    }

    fn true_motion(&mut self, at: usize, side: usize) {
        let corner = i32::from(self.pixels[at - STRIDE - 1]);
        for y in 0..side {
            let row = at + y * STRIDE;
            let base = i32::from(self.pixels[row - 1]) - corner;
            for x in 0..side {
                let above = i32::from(self.pixels[at - STRIDE + x]);
                self.pixels[row + x] = (above + base).clamp(0, 255) as u8;
            }
        }
    }

    /// A guess for 4x4 pixels, by one of ten modes.
    pub(super) fn guess_small(&mut self, at: usize, mode: u8) {
        // The pixels around the block, from the bottom on the left over the
        // corner to the right: L K J I X A B C D E F G H.
        let mut edge = [0_u32; 13];
        for (i, value) in edge[..4].iter_mut().enumerate() {
            *value = self.pixels[at + (3 - i) * STRIDE - 1].into();
        }
        for (value, &pixel) in edge[4..].iter_mut().zip(&self.pixels[at - STRIDE - 1..]) {
            *value = pixel.into();
        }
        let two = |i: usize| ((edge[i] + edge[i + 1] + 1) >> 1) as u8;
        let three =
            |a: usize, b: usize, c: usize| ((edge[a] + 2 * edge[b] + edge[c] + 2) >> 2) as u8;
        // The middle one of three neighbours.
        let near = |i: usize| three(i - 1, i, i + 1);
        let pixels: [[u8; 4]; 4] = match mode {
            0 => {
                let sum: u32 = edge[..4].iter().chain(&edge[5..9]).sum();
                [[((sum + 4) >> 3) as u8; 4]; 4]
            }
            1 => return self.true_motion(at, 4),
            2 => [[5, 6, 7, 8].map(near); 4],
            3 => [
                [near(3); 4],
                [near(2); 4],
                [near(1); 4],
                [three(1, 0, 0); 4],
            ],
            // Down to the right.
            4 => [0, 1, 2, 3].map(|y| [4, 5, 6, 7].map(|x: usize| near(x - y))),
            // Mostly down, a bit to the right.
            5 => [
                [two(4), two(5), two(6), two(7)],
                [near(4), near(5), near(6), near(7)],
                [near(3), two(4), two(5), two(6)],
                [near(2), near(4), near(5), near(6)],
            ],
            // Down to the left.
            6 => [0, 1, 2, 3].map(|y: usize| {
                [0, 1, 2, 3].map(|x: usize| match x + y {
                    6 => three(11, 12, 12),
                    i => near(i + 6),
                })
            }),
            // Mostly down, a bit to the left.
            7 => [
                [two(5), two(6), two(7), two(8)],
                [near(6), near(7), near(8), near(9)],
                [two(6), two(7), two(8), near(10)],
                [near(7), near(8), near(9), near(11)],
            ],
            // Mostly to the right, a bit down.
            8 => [
                [two(3), near(4), near(5), near(6)],
                [two(2), near(3), two(3), near(4)],
                [two(1), near(2), two(2), near(3)],
                [two(0), near(1), two(1), near(2)],
            ],
            // Mostly to the right, a bit up.
            _ => {
                let last = edge[0] as u8;
                [
                    [two(2), near(2), two(1), near(1)],
                    [two(1), near(1), two(0), three(1, 0, 0)],
                    [two(0), three(1, 0, 0), last, last],
                    [last; 4],
                ]
            }
        };
        for (y, row) in pixels.iter().enumerate() {
            self.pixels[at + y * STRIDE..][..4].copy_from_slice(row);
        }
    }

    /// Adds eighths to a pixel.
    fn put(&mut self, at: usize, difference: i32) {
        let value = i32::from(self.pixels[at]) + (difference >> 3);
        self.pixels[at] = value.clamp(0, 255) as u8;
    }

    /// `VP8TransformDC`: only the first coefficient is there.
    pub(super) fn add_flat(&mut self, at: usize, dc: i16) {
        for y in 0..4 {
            for x in 0..4 {
                self.put(at + y * STRIDE + x, i32::from(dc) + 4);
            }
        }
    }

    /// `TransformAC3_C`: only the first coefficient and the ones next to it.
    pub(super) fn add_simple(&mut self, at: usize, coefficients: &[i16]) {
        let [down, right] = [4, 1].map(|i| {
            let (large, small) = (large(coefficients[i].into()), small(coefficients[i].into()));
            [large, small, -small, -large]
        });
        let dc = i32::from(coefficients[0]) + 4;
        for (y, down) in down.into_iter().enumerate() {
            for (x, right) in right.into_iter().enumerate() {
                self.put(at + y * STRIDE + x, dc + down + right);
            }
        }
    }

    /// `Transform_SSE2`: values that are too large wrap around at 16 bits.
    pub(super) fn add_full(&mut self, at: usize, coefficients: &[i16]) {
        let pass = |[a, b, c, d]: [i16; 4]| {
            let even = [a.wrapping_add(c), a.wrapping_sub(c)];
            let odd = [
                wrapped(large(b.into())).wrapping_add(wrapped(small(d.into()))),
                wrapped(small(b.into())).wrapping_sub(wrapped(large(d.into()))),
            ];
            [
                even[0].wrapping_add(odd[0]),
                even[1].wrapping_add(odd[1]),
                even[1].wrapping_sub(odd[1]),
                even[0].wrapping_sub(odd[0]),
            ]
        };
        // Columns first; `half[x]` is one of them.
        let half: [[i16; 4]; 4] =
            [0, 1, 2, 3].map(|x| pass([0, 4, 8, 12].map(|y| coefficients[y + x])));
        for y in 0..4 {
            let row = [
                half[0][y].wrapping_add(4),
                half[1][y],
                half[2][y],
                half[3][y],
            ];
            for (x, difference) in pass(row).into_iter().enumerate() {
                self.put(at + y * STRIDE + x, difference.into());
            }
        }
    }
}

/// Times `sqrt(2) * cos(pi / 8)`
fn large(value: i32) -> i32 {
    ((value * 20091) >> 16) + value
}

/// Times `sqrt(2) * sin(pi / 8)`
fn small(value: i32) -> i32 {
    (value * 35468) >> 16
}

fn wrapped(value: i32) -> i16 {
    value as i16
}

/// `VP8TransformWHT`: the first coefficients of the 16 blocks.
pub(super) fn firsts(input: &[i16; 16]) -> [i16; 16] {
    let mut half = [0_i32; 16];
    for i in 0..4 {
        let [a, b, c, d] = [0, 4, 8, 12].map(|y| i32::from(input[y + i]));
        half[i] = a + d + b + c;
        half[4 + i] = a - d + b - c;
        half[8 + i] = a + d - b - c;
        half[12 + i] = a - d - b + c;
    }
    let mut out = [0; 16];
    for (out, half) in out.chunks_exact_mut(4).zip(half.chunks_exact(4)) {
        let [a, b, c, d] = [half[0] + 3, half[1], half[2], half[3]];
        let sums = [a + d + b + c, a - d + b - c, a + d - b - c, a - d - b + c];
        for (out, sum) in out.iter_mut().zip(sums) {
            *out = wrapped(sum >> 3);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_transforms_agree() {
        let mut coefficients = [0_i16; 16];
        coefficients[0] = -300;
        let with = |f: &dyn Fn(&mut Block)| {
            let mut block = Block::new();
            block.fill(LUMA, 4, 100);
            f(&mut block);
            [0, 1, 2, 3].map(|y| <[u8; 4]>::try_from(block.row(LUMA, y, 4)).unwrap())
        };
        let flat = with(&|b| b.add_flat(LUMA, -300));
        assert_eq!(flat, [[63; 4]; 4]);
        assert_eq!(flat, with(&|b| b.add_simple(LUMA, &coefficients)));
        assert_eq!(flat, with(&|b| b.add_full(LUMA, &coefficients)));
        coefficients[1] = 77;
        coefficients[4] = -501;
        assert_eq!(
            with(&|b| b.add_simple(LUMA, &coefficients)),
            with(&|b| b.add_full(LUMA, &coefficients))
        );
    }

    #[test]
    fn averages_use_what_is_there() {
        let mut block = Block::new();
        block.start_row(true);
        for (left, above, want) in [
            (false, false, 128),
            (true, false, 129),
            (false, true, 127),
            (true, true, 128),
        ] {
            block.guess(LUMA, 16, DC, left, above);
            assert_eq!(block.row(LUMA, 15, 16), [want; 16]);
            block.guess(CHROMA[1], 8, DC, left, above);
            assert_eq!(block.row(CHROMA[1], 7, 8), [want; 8]);
        }
    }

    #[test]
    fn small_guesses_follow_a_slope() {
        // Pixels that rise by 8 from the left to the right continue below.
        let mut block = Block::new();
        for (i, x) in (LUMA - STRIDE - 1..).take(9).enumerate() {
            block.pixels[x] = 8 * i as u8;
        }
        block.guess_small(LUMA, 6);
        for y in 0..3 {
            let want: Vec<u8> = (0..4).map(|x| 8 * (x + y + 2)).collect();
            assert_eq!(block.row(LUMA, y.into(), 4), want);
        }
        block.guess_small(LUMA, 2);
        assert_eq!(block.row(LUMA, 3, 4), [8, 16, 24, 32]);
    }
}

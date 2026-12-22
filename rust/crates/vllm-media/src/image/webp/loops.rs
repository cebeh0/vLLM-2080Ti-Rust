// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The loop filter of a lossy WebP picture: it smooths the borders between
//! blocks. Follows `dec.c` of libwebp 1.6.0 (BSD 3-clause license, Copyright
//! 2010 Google Inc.).

/// How strongly a macroblock is filtered.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Strength {
    /// 0: not at all
    pub(super) limit: i32,
    /// The largest step between neighbours on the same side of a border.
    pub(super) flat: i32,
    /// A larger step next to the border is taken for a detail.
    pub(super) detail: i32,
}

/// Pixels along a border, the first one of them on its far side.
#[derive(Clone, Copy, Debug)]
pub(super) struct Border {
    pub(super) at: usize,
    /// From one pixel to the next along the border and across it.
    pub(super) along: usize,
    pub(super) across: usize,
    pub(super) length: usize,
}

fn signed(value: i32) -> i32 {
    value.clamp(-128, 127)
}

/// Eighths of a step, at most 4 bits and a sign.
fn eighth(value: i32) -> i32 {
    (value >> 3).clamp(-16, 15)
}

fn add(pixel: &mut u8, difference: i32) {
    *pixel = (i32::from(*pixel) + difference).clamp(0, 255) as u8;
}

/// The pixels around one place of a border: four before it, four after it.
struct Around<'a> {
    pixels: &'a mut [u8],
    at: usize,
    across: usize,
}

impl Around<'_> {
    /// Pixel `i` after the border; the one right before it is -1.
    fn get(&self, i: isize) -> i32 {
        self.pixels[self.at.wrapping_add_signed(i * self.across as isize)].into()
    }

    fn change(&mut self, i: isize, difference: i32) {
        let at = self.at.wrapping_add_signed(i * self.across as isize);
        add(&mut self.pixels[at], difference);
    }

    fn step(&self, i: isize) -> i32 {
        (self.get(i) - self.get(i + 1)).abs()
    }

    /// `NeedsFilter`
    fn is_close(&self, limit: i32) -> bool {
        4 * self.step(-1) + (self.get(-2) - self.get(1)).abs() <= 2 * limit + 1
    }

    /// `DoFilter2`
    fn smooth_two(&mut self) {
        let a = 3 * (self.get(0) - self.get(-1)) + signed(self.get(-2) - self.get(1));
        self.change(-1, eighth(a + 3));
        self.change(0, -eighth(a + 4));
    }

    /// `DoFilter4`
    fn smooth_four(&mut self) {
        let a = 3 * (self.get(0) - self.get(-1));
        let (before, after) = (eighth(a + 3), eighth(a + 4));
        let outer = (after + 1) >> 1;
        self.change(-2, outer);
        self.change(-1, before);
        self.change(0, -after);
        self.change(1, -outer);
    }

    /// `DoFilter6`
    fn smooth_six(&mut self) {
        let a = signed(3 * (self.get(0) - self.get(-1)) + signed(self.get(-2) - self.get(1)));
        for (i, weight) in [27, 18, 9].into_iter().enumerate() {
            let difference = (weight * a + 63) >> 7;
            self.change(-1 - i as isize, difference);
            self.change(i as isize, -difference);
        }
    }
}

/// `SimpleVFilter16` and `SimpleHFilter16`
pub(super) fn simple(pixels: &mut [u8], border: Border, limit: i32) {
    for i in 0..border.length {
        let mut around = Around {
            pixels,
            at: border.at + i * border.along,
            across: border.across,
        };
        if around.is_close(limit) {
            around.smooth_two();
        }
    }
}

/// `FilterLoop26` between macroblocks, or `FilterLoop24` inside of one.
pub(super) fn normal(
    pixels: &mut [u8],
    border: Border,
    strength: Strength,
    limit: i32,
    inside: bool,
) {
    for i in 0..border.length {
        let mut around = Around {
            pixels,
            at: border.at + i * border.along,
            across: border.across,
        };
        let is_flat = |&i: &isize| around.step(i) <= strength.flat;
        if !around.is_close(limit) || ![-4, -3, -2, 0, 1, 2].iter().all(is_flat) {
            continue;
        }
        if around.step(-2) > strength.detail || around.step(0) > strength.detail {
            around.smooth_two();
        } else if inside {
            around.smooth_four();
        } else {
            around.smooth_six();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BORDER: Border = Border {
        at: 4,
        along: 8,
        across: 1,
        length: 1,
    };
    const STRENGTH: Strength = Strength {
        limit: 20,
        flat: 5,
        detail: 1,
    };

    #[test]
    fn a_small_step_becomes_a_slope() {
        let mut pixels = [100, 100, 100, 100, 108, 108, 108, 108];
        normal(&mut pixels, BORDER, STRENGTH, 20, false);
        assert_eq!(pixels, [100, 101, 102, 103, 105, 106, 107, 108]);
        let mut pixels = [100, 100, 100, 100, 108, 108, 108, 108];
        normal(&mut pixels, BORDER, STRENGTH, 20, true);
        assert_eq!(pixels, [100, 100, 102, 103, 105, 106, 108, 108]);
        let mut pixels = [100, 100, 100, 100, 108, 108, 108, 108];
        simple(&mut pixels, BORDER, 20);
        assert_eq!(pixels, [100, 100, 100, 102, 106, 108, 108, 108]);
    }

    #[test]
    fn an_edge_of_the_picture_stays() {
        let edge = [100, 100, 100, 100, 120, 120, 120, 120];
        let mut pixels = edge;
        normal(&mut pixels, BORDER, STRENGTH, 20, false);
        simple(&mut pixels, BORDER, 20);
        assert_eq!(pixels, edge);
        // Neighbours on one side that differ too much.
        let mut pixels = [90, 100, 100, 100, 104, 104, 104, 104];
        normal(&mut pixels, BORDER, STRENGTH, 20, false);
        assert_eq!(pixels, [90, 100, 100, 100, 104, 104, 104, 104]);
    }
}

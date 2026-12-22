// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The lossy format of WebP, one key frame of VP8. Follows `vp8_dec.c`,
//! `tree_dec.c`, `quant_dec.c`, `frame_dec.c`, `io_dec.c`, `upsampling.c`,
//! `yuv.h` and `bit_reader_utils.c` of libwebp 1.6.0 (BSD 3-clause license,
//! Copyright 2010 Google Inc.).

use super::loops::{self, Border, Strength};
use super::predict::{self, firsts, Block, CHROMA, LUMA};
use super::tables::{AC, COEFFICIENTS, DC, MODES, UPDATES};
use super::{alpha, small_size};

/// Follows the first three bytes of a key frame.
pub(super) const START: [u8; 3] = [0x9d, 0x01, 0x2a];

/// Order of the coefficients in the stream.
const ORDER: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// The band of each coefficient; the last entry stands behind the end.
const BANDS: [usize; 17] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0];

/// Bits of the large coefficients.
const LARGE: [&[u8]; 4] = [
    &[173, 148, 140],
    &[176, 155, 140, 135],
    &[180, 157, 141, 134, 130],
    &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129],
];

/// The tree of the modes of a 4x4 block: a mode as a negative number, or the
/// place where the tree goes on.
const MODE_TREE: [i8; 18] = [
    0, 1, -1, 2, -2, 3, 4, 6, -3, 5, -4, -5, -6, 7, -7, 8, -8, -9,
];

/// `VP8BitReader`
#[derive(Debug)]
struct Bits<'a> {
    data: &'a [u8],
    value: u64,
    /// Bits of `value` beyond the eight that are looked at.
    more: i32,
    range: u32,
    /// Something behind the end was needed.
    ended: bool,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut bits = Self {
            data,
            value: 0,
            more: -8,
            range: 254,
            ended: false,
        };
        bits.load();
        bits
    }

    fn load(&mut self) {
        if let Some((part, rest)) = self.data.split_first_chunk::<7>() {
            let part = part.iter().fold(0, |sum, &b| sum << 8 | u64::from(b));
            self.value = self.value << 56 | part;
            self.more += 56;
            self.data = rest;
        } else if let Some((&byte, rest)) = self.data.split_first() {
            self.value = self.value << 8 | u64::from(byte);
            self.more += 8;
            self.data = rest;
        } else if !self.ended {
            self.value <<= 8;
            self.more += 8;
            self.ended = true;
        } else {
            self.more = 0;
        }
    }

    /// A bit that is 0 with a probability of `zero / 256`.
    #[inline]
    fn get(&mut self, zero: u8) -> bool {
        if self.more < 0 {
            self.load();
        }
        let split = (self.range * u32::from(zero)) >> 8;
        let bit = (self.value >> self.more) as u32 > split;
        let range = if bit {
            self.value -= u64::from(split + 1) << self.more;
            self.range - split
        } else {
            split + 1
        };
        let shift = range.leading_zeros() - 24;
        self.more -= shift as i32;
        self.range = (range << shift) - 1;
        bit
    }

    /// `VP8GetSigned`: the sign of a coefficient. This is an even chance too,
    /// but data that starts with 0xff makes `value` larger than any range, and
    /// then the difference wraps around.
    fn sign(&mut self) -> bool {
        if self.more < 0 {
            self.load();
        }
        let split = self.range >> 1;
        let value = (self.value >> self.more) as u32;
        let is_negative = (split.wrapping_sub(value) as i32) < 0;
        if is_negative {
            self.value -= u64::from(split + 1) << self.more;
            self.range -= 1;
        }
        self.range |= 1;
        self.more -= 1;
        is_negative
    }

    fn flag(&mut self) -> bool {
        self.get(128)
    }

    fn number(&mut self, bits: u32) -> i32 {
        (0..bits).fold(0, |sum, _| sum << 1 | i32::from(self.flag()))
    }

    fn signed(&mut self, bits: u32) -> i32 {
        let value = self.number(bits);
        if self.flag() {
            -value
        } else {
            value
        }
    }

    /// A signed number that may be missing.
    fn optional(&mut self, bits: u32) -> Option<i32> {
        self.flag().then(|| self.signed(bits))
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Segment {
    quantizer: i32,
    filter: i32,
}

/// Steps of the first coefficient and of the others.
type Steps = [i32; 2];

#[derive(Clone, Copy, Debug, Default)]
struct Quantizer {
    luma: Steps,
    firsts: Steps,
    chroma: Steps,
}

/// What comes before the macroblocks.
struct Header<'a> {
    width: usize,
    height: usize,
    bits: Bits<'a>,
    parts: Vec<Bits<'a>>,
    /// Probabilities for the segment of a macroblock.
    segments: Option<[u8; 3]>,
    quantizers: [Quantizer; 4],
    /// By segment, and for macroblocks of 4x4 blocks.
    strengths: [[Strength; 2]; 4],
    filter: Option<Filter>,
    coefficients: Box<[[[[u8; 11]; 3]; 8]; 4]>,
    /// The probability that a macroblock has coefficients, if any has none.
    skips: Option<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Filter {
    Simple,
    Normal,
}

/// `VP8GetInfo`: the size of the picture. `length` is without the byte that
/// fills the chunk.
pub(super) fn features(data: &[u8], length: usize) -> Option<(u32, u32)> {
    let head = data.get(..10)?;
    let bits = super::u24(head, 0);
    let (width, height) = small_size(&head[6..]);
    let is_good = head[3..6] == START
        // A key frame, of a known profile, that is shown.
        && bits & 1 == 0
        && bits >> 1 & 7 <= 3
        && bits >> 4 & 1 == 1
        && ((bits >> 5) as usize) < length
        && width > 0
        && height > 0;
    is_good.then_some((width, height))
}

impl<'a> Header<'a> {
    /// `VP8GetHeaders`
    fn read(data: &'a [u8]) -> Option<Self> {
        let (width, height) = small_size(data.get(6..10)?);
        let first = (super::u24(data, 0) >> 5) as usize;
        let data = &data[10..];
        let mut bits = Bits::new(data.get(..first)?);
        // The color space, and whether values have to be limited.
        bits.number(2);

        let mut segments = [Segment::default(); 4];
        let (mut map, mut absolute) = (None, true);
        let has_segments = bits.flag();
        if has_segments {
            let has_map = bits.flag();
            if bits.flag() {
                absolute = bits.flag();
                for segment in &mut segments {
                    segment.quantizer = bits.optional(7).unwrap_or(0);
                }
                for segment in &mut segments {
                    segment.filter = bits.optional(6).unwrap_or(0);
                }
            }
            if has_map {
                let mut probability = || {
                    if bits.flag() {
                        bits.number(8) as u8
                    } else {
                        255
                    }
                };
                map = Some([probability(), probability(), probability()]);
            }
        }
        if bits.ended {
            return None;
        }

        let simple = bits.flag();
        let level = bits.number(6);
        let sharpness = bits.number(3);
        let mut deltas = [0; 8];
        let has_deltas = bits.flag();
        if has_deltas && bits.flag() {
            for delta in &mut deltas {
                *delta = bits.optional(6).unwrap_or(0);
            }
        }
        if bits.ended {
            return None;
        }
        let filter = match (level, simple) {
            (0, _) => None,
            (_, true) => Some(Filter::Simple),
            (_, false) => Some(Filter::Normal),
        };

        let parts = parts(&data[first..], 1 << bits.number(2))?;

        let base = bits.number(7);
        let mut delta = || bits.optional(4).unwrap_or(0);
        let deltas_of_steps = [delta(), delta(), delta(), delta(), delta()];
        let quantizers = segments.map(|segment| {
            let base = match (has_segments, absolute) {
                (true, true) => segment.quantizer,
                (true, false) => segment.quantizer + base,
                (false, _) => base,
            };
            Quantizer::new(base, deltas_of_steps)
        });
        let strengths = segments.map(|segment| {
            let level = match (has_segments, absolute) {
                (true, true) => segment.filter,
                (true, false) => segment.filter + level,
                (false, _) => level,
            };
            // The first kind of reference frame, and the first kind of mode.
            let (whole, small) = if has_deltas {
                (deltas[0], deltas[0] + deltas[4])
            } else {
                (0, 0)
            };
            [whole, small].map(|delta| strength(level + delta, sharpness))
        });

        // Whether the probabilities are kept for the next frame.
        bits.flag();
        let mut coefficients = Box::new(COEFFICIENTS);
        let values = coefficients.as_flattened_mut().as_flattened_mut();
        let updates = UPDATES.as_flattened().as_flattened();
        for (value, &update) in values
            .as_flattened_mut()
            .iter_mut()
            .zip(updates.as_flattened())
        {
            if bits.get(update) {
                *value = bits.number(8) as u8;
            }
        }
        let skips = bits.flag().then(|| bits.number(8) as u8);
        Some(Self {
            width: width as usize,
            height: height as usize,
            bits,
            parts,
            segments: map,
            quantizers,
            strengths,
            filter,
            coefficients,
            skips,
        })
    }
}

/// `ParsePartitions`: the rows of macroblocks take turns with these.
fn parts(data: &[u8], count: usize) -> Option<Vec<Bits<'_>>> {
    let sizes = 3 * (count - 1);
    let mut rest = data.get(sizes..)?;
    let mut parts = Vec::with_capacity(count);
    for size in data[..sizes].chunks_exact(3) {
        let size = super::u24(size, 0) as usize;
        let (part, more) = rest.split_at(size.min(rest.len()));
        parts.push(Bits::new(part));
        rest = more;
    }
    if rest.is_empty() {
        return None;
    }
    parts.push(Bits::new(rest));
    Some(parts)
}

impl Quantizer {
    /// `VP8ParseQuant`
    fn new(base: i32, deltas: [i32; 5]) -> Self {
        let dc = |delta: i32, last: i32| i32::from(DC[(base + delta).clamp(0, last) as usize]);
        let ac = |delta: i32| i32::from(AC[(base + delta).clamp(0, 127) as usize]);
        Self {
            luma: [dc(deltas[0], 127), ac(0)],
            firsts: [
                2 * dc(deltas[1], 127),
                ((ac(deltas[2]) * 101_581) >> 16).max(8),
            ],
            chroma: [dc(deltas[3], 117), ac(deltas[4])],
        }
    }
}

/// `PrecomputeFilterStrengths`
fn strength(level: i32, sharpness: i32) -> Strength {
    let level = level.clamp(0, 63);
    if level == 0 {
        return Strength::default();
    }
    let flat = match sharpness {
        0 => level,
        1..=4 => (level >> 1).min(9 - sharpness),
        _ => (level >> 2).min(9 - sharpness),
    };
    let flat = flat.max(1);
    Strength {
        limit: 2 * level + flat,
        flat,
        detail: match level {
            40.. => 2,
            15.. => 1,
            _ => 0,
        },
    }
}

/// `ParseIntraMode`
#[derive(Clone, Debug, Default)]
struct Modes {
    segment: usize,
    skipped: bool,
    /// One mode for all of the luma, or one for each 4x4 block.
    whole: bool,
    luma: [u8; 16],
    chroma: u8,
}

impl Header<'_> {
    fn modes(&mut self, above: &mut [u8; 4], left: &mut [u8; 4]) -> Modes {
        let bits = &mut self.bits;
        let segment = match self.segments {
            None => 0,
            Some([first, low, high]) => {
                if bits.get(first) {
                    2 + usize::from(bits.get(high))
                } else {
                    usize::from(bits.get(low))
                }
            }
        };
        let skipped = self.skips.is_some_and(|skips| bits.get(skips));
        let whole = bits.get(145);
        let mut luma = [0; 16];
        if whole {
            let mode = if bits.get(156) {
                if bits.get(128) {
                    predict::TRUE_MOTION
                } else {
                    predict::HORIZONTAL
                }
            } else if bits.get(163) {
                predict::VERTICAL
            } else {
                predict::DC
            };
            luma[0] = mode;
            (*above, *left) = ([mode; 4], [mode; 4]);
        } else {
            for (row, left) in luma.chunks_exact_mut(4).zip(left) {
                for (mode, above) in row.iter_mut().zip(&mut *above) {
                    let zeros = &MODES[usize::from(*above)][usize::from(*left)];
                    let mut at = 0;
                    loop {
                        let next = MODE_TREE[2 * at + usize::from(bits.get(zeros[at]))];
                        if next <= 0 {
                            *mode = next.unsigned_abs();
                            break;
                        }
                        at = next as usize;
                    }
                    (*above, *left) = (*mode, *mode);
                }
            }
        }
        let chroma = if !bits.get(142) {
            predict::DC
        } else if !bits.get(114) {
            predict::VERTICAL
        } else if bits.get(183) {
            predict::TRUE_MOTION
        } else {
            predict::HORIZONTAL
        };
        Modes {
            segment,
            skipped,
            whole,
            luma,
            chroma,
        }
    }
}

/// `GetLargeValue`: two and more.
fn large(bits: &mut Bits, zeros: &[u8; 11]) -> i32 {
    if !bits.get(zeros[3]) {
        if !bits.get(zeros[4]) {
            return 2;
        }
        return 3 + i32::from(bits.get(zeros[5]));
    }
    if !bits.get(zeros[6]) {
        if !bits.get(zeros[7]) {
            return 5 + i32::from(bits.get(159));
        }
        let high = 2 * i32::from(bits.get(165));
        return 7 + high + i32::from(bits.get(145));
    }
    let high = usize::from(bits.get(zeros[8]));
    let kind = 2 * high + usize::from(bits.get(zeros[9 + high]));
    let more = LARGE[kind]
        .iter()
        .fold(0, |sum, &zero| sum << 1 | i32::from(bits.get(zero)));
    more + 3 + (8 << kind)
}

/// `GetCoeffs`: how many coefficients the block has up to the last one that
/// is not 0. `context` tells how many of the neighbours have some.
fn coefficients(
    bits: &mut Bits,
    bands: &[[[u8; 11]; 3]; 8],
    context: usize,
    steps: Steps,
    first: usize,
    out: &mut [i16],
) -> usize {
    let mut n = first;
    let mut zeros = &bands[BANDS[n]][context];
    while n < 16 {
        if !bits.get(zeros[0]) {
            return n;
        }
        while !bits.get(zeros[1]) {
            n += 1;
            zeros = &bands[BANDS[n]][0];
            if n == 16 {
                return 16;
            }
        }
        let next = &bands[BANDS[n + 1]];
        let value;
        if bits.get(zeros[2]) {
            value = large(bits, zeros);
            zeros = &next[2];
        } else {
            value = 1;
            zeros = &next[1];
        }
        let value = if bits.sign() { -value } else { value };
        out[ORDER[n]] = (value * steps[usize::from(n > 0)]) as i16;
        n += 1;
    }
    16
}

/// How much of a block there is; decides on the transform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
enum Amount {
    #[default]
    None,
    First,
    Three,
    All,
}

impl Amount {
    /// `NzCodeBits`
    fn of(count: usize, first: i16) -> Self {
        match count {
            4.. => Self::All,
            2.. => Self::Three,
            _ if first != 0 => Self::First,
            _ => Self::None,
        }
    }
}

/// Which blocks at the border of a macroblock have coefficients.
#[derive(Clone, Copy, Debug, Default)]
struct Border4 {
    luma: [bool; 4],
    chroma: [[bool; 2]; 2],
    firsts: bool,
}

/// The coefficients of a macroblock: 16 blocks of luma, then 4 of each
/// chroma plane.
struct Residual {
    values: [i16; 24 * 16],
    amounts: [Amount; 24],
}

impl Residual {
    fn block(&self, index: usize) -> &[i16] {
        &self.values[16 * index..][..16]
    }

    /// `ParseResiduals`; returns whether there is anything.
    fn read(
        &mut self,
        bits: &mut Bits,
        zeros: &[[[[u8; 11]; 3]; 8]; 4],
        quantizer: &Quantizer,
        whole: bool,
        (above, left): (&mut Border4, &mut Border4),
    ) -> bool {
        self.values.fill(0);
        let mut first = 0;
        let mut kind = 3;
        if whole {
            let mut values = [0; 16];
            let context = usize::from(above.firsts) + usize::from(left.firsts);
            let count = coefficients(bits, &zeros[1], context, quantizer.firsts, 0, &mut values);
            (above.firsts, left.firsts) = (count > 0, count > 0);
            let values = if count > 1 {
                firsts(&values)
            } else {
                [((i32::from(values[0]) + 3) >> 3) as i16; 16]
            };
            for (block, value) in self.values.chunks_exact_mut(16).zip(values) {
                block[0] = value;
            }
            (first, kind) = (1, 0);
        }
        let mut read =
            |index: usize, kind: usize, steps, first, above: &mut bool, left: &mut bool| {
                let block = &mut self.values[16 * index..][..16];
                let context = usize::from(*above) + usize::from(*left);
                let count = coefficients(bits, &zeros[kind], context, steps, first, block);
                (*above, *left) = (count > first, count > first);
                self.amounts[index] = Amount::of(count, block[0]);
            };
        for (y, left) in left.luma.iter_mut().enumerate() {
            for (x, above) in above.luma.iter_mut().enumerate() {
                read(4 * y + x, kind, quantizer.luma, first, above, left);
            }
        }
        for (plane, (above, left)) in above.chroma.iter_mut().zip(&mut left.chroma).enumerate() {
            for (y, left) in left.iter_mut().enumerate() {
                for (x, above) in above.iter_mut().enumerate() {
                    let index = 16 + 4 * plane + 2 * y + x;
                    read(index, 2, quantizer.chroma, 0, above, left);
                }
            }
        }
        self.amounts.iter().any(|&amount| amount != Amount::None)
    }
}

/// The samples of the picture, up to whole macroblocks.
struct Planes {
    /// Luma, and the two chroma planes with half of the size.
    samples: [Vec<u8>; 3],
    strides: [usize; 3],
}

struct Decoder<'a> {
    header: Header<'a>,
    /// Macroblocks across and down.
    wide: usize,
    high: usize,
    planes: Planes,
    /// Strength of the filter, and whether it works inside of a macroblock.
    filters: Vec<(Strength, bool)>,
}

impl<'a> Decoder<'a> {
    fn new(header: Header<'a>) -> Self {
        let (wide, high) = (header.width.div_ceil(16), header.height.div_ceil(16));
        let strides = [16 * wide, 8 * wide, 8 * wide];
        let count = wide * high;
        Self {
            header,
            wide,
            high,
            planes: Planes {
                samples: [256, 64, 64].map(|size| vec![0; size * count]),
                strides,
            },
            filters: Vec::with_capacity(count),
        }
    }

    /// `ParseFrame`
    fn run(&mut self) -> Option<()> {
        let mut modes_above = vec![[0; 4]; self.wide];
        let mut above = vec![Border4::default(); self.wide];
        let mut row = Vec::with_capacity(self.wide);
        let mut block = Block::new();
        let mut residual = Residual {
            values: [0; 24 * 16],
            amounts: [Amount::None; 24],
        };
        for y in 0..self.high {
            let mut modes_left = [0; 4];
            row.clear();
            for modes_above in &mut modes_above {
                row.push(self.header.modes(modes_above, &mut modes_left));
            }
            if self.header.bits.ended {
                return None;
            }
            let part = y % self.header.parts.len();
            let mut left = Border4::default();
            block.start_row(y == 0);
            for (x, (modes, above)) in row.iter().zip(&mut above).enumerate() {
                let bits = &mut self.header.parts[part];
                let mut some = false;
                if modes.skipped {
                    // The coefficients of the coefficients are left alone.
                    let keep = |border: &Border4| !modes.whole && border.firsts;
                    for border in [&mut *above, &mut left] {
                        *border = Border4 {
                            firsts: keep(border),
                            ..Border4::default()
                        };
                    }
                    residual.amounts.fill(Amount::None);
                } else {
                    some = residual.read(
                        bits,
                        &self.header.coefficients,
                        &self.header.quantizers[modes.segment],
                        modes.whole,
                        (above, &mut left),
                    );
                }
                if bits.ended {
                    return None;
                }
                let strength = self.header.strengths[modes.segment][usize::from(!modes.whole)];
                self.filters.push((strength, !modes.whole || some));
                self.draw(&mut block, modes, &residual, x, y);
            }
        }
        self.smooth();
        Some(())
    }

    /// `ReconstructRow` for one macroblock
    fn draw(&mut self, block: &mut Block, modes: &Modes, residual: &Residual, x: usize, y: usize) {
        let Planes { samples, strides } = &mut self.planes;
        let places = [(LUMA, 16), (CHROMA[0], 8), (CHROMA[1], 8)];
        if x > 0 {
            block.step();
        }
        if y > 0 {
            for (i, (at, side)) in places.into_iter().enumerate() {
                let start = (y * side - 1) * strides[i] + x * side;
                block.set_above(at, &samples[i][start..start + side]);
            }
            // At the right end, the last pixel goes on.
            let start = (16 * y - 1) * strides[0] + 16 * (x + 1);
            let right = if x + 1 < self.wide {
                samples[0][start..start + 4].to_vec()
            } else {
                vec![samples[0][start - 1]; 4]
            };
            block.set_above(LUMA + 16, &right);
        }

        let place = |i: usize| (4 * (i / 4), 4 * (i % 4));
        if modes.whole {
            block.guess(LUMA, 16, modes.luma[0], x > 0, y > 0);
        } else {
            block.repeat_above_right();
        }
        for (i, &mode) in modes.luma.iter().enumerate() {
            let (down, right) = place(i);
            let at = Block::place(LUMA, down, right);
            if !modes.whole {
                block.guess_small(at, mode);
            }
            match residual.amounts[i] {
                Amount::None => {}
                Amount::First => block.add_flat(at, residual.block(i)[0]),
                Amount::Three => block.add_simple(at, residual.block(i)),
                Amount::All => block.add_full(at, residual.block(i)),
            }
        }
        for (plane, start) in CHROMA.into_iter().enumerate() {
            block.guess(start, 8, modes.chroma, x > 0, y > 0);
            let blocks = 16 + 4 * plane..20 + 4 * plane;
            let amounts = &residual.amounts[blocks.clone()];
            // One transform is taken for the whole plane.
            let more = amounts.iter().any(|&amount| amount > Amount::First);
            for (i, index) in blocks.enumerate() {
                let at = Block::place(start, 4 * (i / 2), 4 * (i % 2));
                let values = residual.block(index);
                if more {
                    block.add_full(at, values);
                } else if values[0] != 0 && residual.amounts[index] != Amount::None {
                    block.add_flat(at, values[0]);
                }
            }
        }

        for (i, (at, side)) in places.into_iter().enumerate() {
            for row in 0..side {
                let start = (y * side + row) * strides[i] + x * side;
                samples[i][start..start + side].copy_from_slice(block.row(at, row, side));
            }
        }
    }

    /// `FilterRow` for the whole picture: the guesses come from pixels that
    /// are not filtered, so this can wait until all of them are there.
    fn smooth(&mut self) {
        let Some(filter) = self.header.filter else {
            return;
        };
        for (i, &(strength, inside)) in self.filters.iter().enumerate() {
            if strength.limit == 0 {
                continue;
            }
            let (x, y) = (i % self.wide, i / self.wide);
            let planes = if filter == Filter::Simple { 1 } else { 3 };
            let sides = [16, 8, 8];
            // Across all planes: the left border, those inside, then the
            // upper one and those below it.
            for (is_column, at_edge) in [(true, x == 0), (false, y == 0)] {
                for plane in 0..planes {
                    let (side, stride) = (sides[plane], self.planes.strides[plane]);
                    let start = y * side * stride + x * side;
                    let (along, across) = if is_column { (stride, 1) } else { (1, stride) };
                    for offset in (0..side).step_by(4) {
                        if offset == 0 && at_edge || offset > 0 && !inside {
                            continue;
                        }
                        let border = Border {
                            at: start + offset * across,
                            along,
                            across,
                            length: side,
                        };
                        let limit = strength.limit + if offset == 0 { 4 } else { 0 };
                        let samples = &mut self.planes.samples[plane];
                        if filter == Filter::Simple {
                            loops::simple(samples, border, limit);
                        } else {
                            loops::normal(samples, border, strength, limit, offset > 0);
                        }
                    }
                }
            }
        }
    }
}

/// `VP8YuvToRgb`
fn to_rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let times = |value: u8, factor: i32| (i32::from(value) * factor) >> 8;
    let y = times(y, 19077);
    [
        y + times(v, 26149) - 14234,
        y - times(u, 6419) - times(v, 13320) + 8708,
        y + times(u, 33050) - 17685,
    ]
    .map(|value| (value >> 6).clamp(0, 255) as u8)
}

/// `UPSAMPLE_FUNC`: chroma for the pixels of a row, from the row of chroma
/// that is `near` and the one that is `far`.
fn enlarge(near: &[u8], far: &[u8], out: &mut [u8]) {
    let [near, far] = [near, far].map(|row| row.iter().map(|&v| u32::from(v)));
    let mut pairs = near.zip(far);
    let Some((mut left_near, mut left_far)) = pairs.next() else {
        return;
    };
    let end = |near: u32, far: u32| ((3 * near + far + 2) >> 2) as u8;
    out[0] = end(left_near, left_far);
    let mut pixels = out[1..].chunks_exact_mut(2);
    for ((near, far), pixels) in pairs.zip(&mut pixels) {
        let sum = left_near + near + left_far + far + 8;
        let one = (sum + 2 * (near + left_far)) >> 3;
        let other = (sum + 2 * (left_near + far)) >> 3;
        pixels[0] = ((one + left_near) >> 1) as u8;
        pixels[1] = ((other + near) >> 1) as u8;
        (left_near, left_far) = (near, far);
    }
    if let [last] = pixels.into_remainder() {
        *last = end(left_near, left_far);
    }
}

/// `WebPDecode`: gives the picture to `put`, row by row.
pub(super) fn draw(
    data: &[u8],
    alpha: Option<&[u8]>,
    mut put: impl FnMut(usize, &[[u8; 4]]),
) -> Option<()> {
    let header = Header::read(data)?;
    let (width, height) = (header.width, header.height);
    let mut decoder = Decoder::new(header);
    decoder.run()?;
    let alpha = match alpha {
        Some(alpha) => Some(alpha::plane(alpha, width, height)?),
        None => None,
    };
    let Planes { samples, strides } = &decoder.planes;
    let half = width.div_ceil(2);
    let mut chroma = [vec![0; width], vec![0; width]];
    let mut line = vec![[0, 0, 0, 255]; width];
    for y in 0..height {
        // Every row of chroma is between two rows of pixels; the next one is
        // below for odd rows, except for the last.
        let near = y / 2;
        let far = if y % 2 == 0 {
            near.saturating_sub(1)
        } else {
            (near + 1).min(height.div_ceil(2) - 1)
        };
        for (i, out) in chroma.iter_mut().enumerate() {
            let row = |y: usize| &samples[i + 1][y * strides[i + 1]..][..half];
            enlarge(row(near), row(far), out);
        }
        let luma = &samples[0][y * strides[0]..][..width];
        for (x, pixel) in line.iter_mut().enumerate() {
            pixel[..3].copy_from_slice(&to_rgb(luma[x], chroma[0][x], chroma[1][x]));
        }
        if let Some(alpha) = &alpha {
            for (pixel, &alpha) in line.iter_mut().zip(&alpha[y * width..]) {
                pixel[3] = alpha;
            }
        }
        put(y, &line);
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_end_with_the_data() {
        // Eight more bits are looked at than are used up, and the very first
        // one costs nothing.
        let mut bits = Bits::new(&[0; 3]);
        assert_eq!(bits.number(17), 0);
        assert!(!bits.ended);
        // The last of these uses up all bits, the next one needs more.
        bits.number(2);
        assert!(bits.ended);
        assert!(Bits::new(&[]).ended);
        let mut bits = Bits::new(&[0xff; 9]);
        assert_eq!(bits.number(8), 0xff);
    }

    #[test]
    fn signs_are_even_chances() {
        let data: Vec<u8> = (0..200_u32).map(|i| (i * i * 37 % 251) as u8).collect();
        let [mut one, mut other] = [Bits::new(&data), Bits::new(&data)];
        assert_eq!(one.get(77), other.get(77));
        for zero in (1..=255).cycle().take(500) {
            assert_eq!(one.sign(), other.flag());
            assert_eq!(one.get(zero), other.get(zero));
        }
        assert!(!one.ended);
    }

    #[test]
    fn reading_on_after_the_end_is_harmless() {
        let mut bits = Bits::new(&[0x80, 0x7f]);
        for zero in (0..=255).cycle().take(5000) {
            bits.get(zero);
        }
        assert!(bits.ended);
    }

    #[test]
    fn colors() {
        assert_eq!(to_rgb(16, 128, 128), [0, 0, 0]);
        assert_eq!(to_rgb(235, 128, 128), [255, 255, 255]);
        assert_eq!(to_rgb(126, 128, 128), [128, 128, 128]);
    }

    #[test]
    fn chroma_between_two_rows() {
        let mut out = [0; 4];
        enlarge(&[100, 100], &[100, 100], &mut out);
        assert_eq!(out, [100; 4]);
        enlarge(&[0, 160], &[0, 160], &mut out);
        assert_eq!(out, [0, 40, 120, 160]);
        enlarge(&[160], &[0], &mut out[..1]);
        assert_eq!(out[0], 120);
        enlarge(&[0, 16], &[0, 16], &mut out[..3]);
        assert_eq!(out[..3], [0, 4, 12]);
    }

    #[test]
    fn strengths() {
        let values = |s: Strength| (s.limit, s.flat, s.detail);
        assert_eq!(values(strength(0, 0)), (0, 0, 0));
        assert_eq!(values(strength(99, 0)), (189, 63, 2));
        assert_eq!(values(strength(30, 3)), (66, 6, 1));
        assert_eq!(values(strength(3, 7)), (7, 1, 0));
    }
}

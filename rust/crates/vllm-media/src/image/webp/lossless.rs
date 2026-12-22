// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The lossless format of WebP. Follows `vp8l_dec.c`, `huffman_utils.c`,
//! `bit_reader_utils.c` and `lossless.c` of libwebp 1.6.0 (BSD 3-clause
//! license, Copyright 2010 Google Inc.).

use super::tables::NEAR;

pub(super) const MAGIC: u8 = 0x2f;

/// Literals and lengths of the first code; the size of the color cache is
/// added to it. Then red, blue, alpha and the distances.
const SYMBOLS: [usize; 5] = [256 + 24, 256, 256, 256, 40];
const GREEN: usize = 0;
const RED: usize = 1;
const BLUE: usize = 2;
const ALPHA: usize = 3;
const DISTANCE: usize = 4;

/// The longest code, and the part of it that the first table resolves.
const LONGEST: usize = 15;
const DIRECT: usize = 8;

/// Order in which the lengths of the code for code lengths are stored.
const LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

const BLACK: u32 = 0xff00_0000;

/// `VP8LBitReader`. A read beyond the end is noticed late, and what it gives
/// can end up in the picture, so this one works on the same 64 bits.
#[derive(Debug)]
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    value: u64,
    used: u32,
    ended: bool,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        let at = data.len().min(8);
        let mut first = [0; 8];
        first[..at].copy_from_slice(&data[..at]);
        Self {
            data,
            at,
            value: u64::from_le_bytes(first),
            used: 0,
            ended: false,
        }
    }

    /// `VP8LIsEndOfStream`
    fn is_over(&self) -> bool {
        self.ended || (self.at == self.data.len() && self.used > 64)
    }

    fn end(&mut self) {
        self.ended = true;
        self.used = 0;
    }

    fn shift(&mut self) {
        while self.used >= 8 && self.at < self.data.len() {
            self.value = self.value >> 8 | u64::from(self.data[self.at]) << 56;
            self.at += 1;
            self.used -= 8;
        }
        if self.is_over() {
            self.end();
        }
    }

    /// `VP8LFillBitWindow`: at least 32 bits can be looked at.
    fn fill(&mut self) {
        if self.used >= 32 {
            self.shift();
        }
    }

    fn peek(&self) -> u32 {
        (self.value >> (self.used & 63)) as u32
    }

    fn read(&mut self, count: u32) -> u32 {
        if self.ended {
            self.end();
            return 0;
        }
        let value = self.peek() & ((1 << count) - 1);
        self.used += count;
        self.shift();
        value
    }

    fn flag(&mut self) -> bool {
        self.read(1) != 0
    }
}

/// A prefix code.
#[derive(Clone, Debug)]
enum Code {
    /// The only symbol takes no bits.
    Single(u16),
    Table {
        direct: u32,
        /// Length and symbol. An entry that is longer than `direct` bits says
        /// where the table for the rest of the code is.
        entries: Vec<(u8, u16)>,
    },
}

impl Code {
    /// `VP8LBuildHuffmanTable`
    fn new(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0_usize; LONGEST + 1];
        for &length in lengths {
            *counts.get_mut(usize::from(length))? += 1;
        }
        counts[0] = 0;
        let total: usize = counts.iter().sum();
        let longest = counts.iter().rposition(|&count| count > 0)?;
        if (1..LONGEST).any(|length| counts[length] > 1 << length) {
            return None;
        }
        if total == 1 {
            let symbol = lengths.iter().position(|&length| length > 0)?;
            return Some(Self::Single(symbol as u16));
        }
        // Every bit pattern has to be the start of a code.
        let mut open = 1_usize;
        for &count in &counts[1..=longest] {
            open = (2 * open).checked_sub(count)?;
        }
        if open != 0 {
            return None;
        }

        let mut next = [0_u32; LONGEST + 2];
        for length in 1..=longest {
            next[length + 1] = (next[length] + counts[length] as u32) << 1;
        }
        // The first bit of a code is the lowest of the stream.
        let mut codes = Vec::with_capacity(total);
        for (symbol, &length) in lengths.iter().enumerate().filter(|(_, &l)| l > 0) {
            let length = usize::from(length);
            let code = next[length].reverse_bits() >> (32 - length);
            next[length] += 1;
            codes.push((length, code as usize, symbol as u16));
        }
        let direct = longest.min(DIRECT);
        let mut entries = vec![(0, 0); 1 << direct];
        // The longest code with each of the starts decides on the size of the
        // second table.
        for &(length, code, _) in codes.iter().filter(|code| code.0 > direct) {
            let entry: &mut (u8, u16) = &mut entries[code & ((1 << direct) - 1)];
            entry.0 = entry.0.max(length as u8);
        }
        for start in 0..1 << direct {
            let length = usize::from(entries[start].0);
            if length > 0 {
                entries[start].1 = entries.len() as u16;
                entries.resize(entries.len() + (1 << (length - direct)), (0, 0));
            }
        }
        for (length, code, symbol) in codes {
            let (first, code, length, size) = if length <= direct {
                (0, code, length, direct)
            } else {
                let (longest, first) = entries[code & ((1 << direct) - 1)];
                let size = usize::from(longest) - direct;
                (usize::from(first), code >> direct, length - direct, size)
            };
            for rest in 0..1 << (size - length) {
                entries[first + (rest << length | code)] = (length as u8, symbol);
            }
        }
        Some(Self::Table {
            direct: direct as u32,
            entries,
        })
    }

    #[inline]
    fn read(&self, bits: &mut Bits) -> usize {
        match self {
            Self::Single(symbol) => usize::from(*symbol),
            Self::Table { direct, entries } => {
                let mut start = 0;
                let mut width = *direct;
                loop {
                    let index = start + (bits.peek() & ((1 << width) - 1)) as usize;
                    let (length, symbol) = entries[index];
                    if start > 0 || u32::from(length) <= width {
                        bits.used += u32::from(length);
                        return usize::from(symbol);
                    }
                    bits.used += width;
                    start = usize::from(symbol);
                    width = u32::from(length) - width;
                }
            }
        }
    }

    /// `ReadHuffmanCodeLengths`
    fn read_lengths(bits: &mut Bits, symbols: usize) -> Option<Vec<u8>> {
        let mut first = [0; 19];
        let count = bits.read(4) as usize + 4;
        for &place in &LENGTH_ORDER[..count] {
            first[place] = bits.read(3) as u8;
        }
        let code = Self::new(&first)?;
        let mut left = symbols;
        if bits.flag() {
            let width = 2 + 2 * bits.read(3);
            left = 2 + bits.read(width) as usize;
            if left > symbols {
                return None;
            }
        }
        let mut lengths = Vec::with_capacity(symbols);
        let mut previous = 8;
        while lengths.len() < symbols && left > 0 {
            left -= 1;
            bits.fill();
            let (width, least, length) = match code.read(bits) {
                16 => (2, 3, previous),
                17 => (3, 3, 0),
                18 => (7, 11, 0),
                length => {
                    lengths.push(length as u8);
                    if length != 0 {
                        previous = length as u8;
                    }
                    continue;
                }
            };
            let end = lengths.len() + bits.read(width) as usize + least;
            if end > symbols {
                return None;
            }
            lengths.resize(end, length);
        }
        lengths.resize(symbols, 0);
        Some(lengths)
    }

    /// `ReadHuffmanCode`
    fn load(bits: &mut Bits, symbols: usize) -> Option<Self> {
        let lengths = if bits.flag() {
            let two = bits.flag();
            let width = if bits.flag() { 8 } else { 1 };
            // Symbols that the code cannot have do not count.
            let mut lengths = vec![0; 256.max(symbols)];
            lengths[bits.read(width) as usize] = 1;
            if two {
                lengths[bits.read(8) as usize] = 1;
            }
            lengths.truncate(symbols);
            lengths
        } else {
            Self::read_lengths(bits, symbols)?
        };
        if bits.ended {
            return None;
        }
        Self::new(&lengths)
    }
}

/// `VP8LSubSampleSize`
fn tiles(side: usize, bits: u32) -> usize {
    (side + (1 << bits) - 1) >> bits
}

/// How the pixels of an image are stored.
struct Codes {
    cache_bits: u32,
    /// The size of the tiles that have the same codes, as a power of two.
    tile_bits: u32,
    /// Which codes a tile has.
    tiles: Vec<u32>,
    groups: Vec<Option<[Code; 5]>>,
}

impl Codes {
    /// The part of `DecodeImageStream` before the pixels.
    fn load(bits: &mut Bits, width: usize, height: usize, top: bool) -> Option<Self> {
        let mut cache_bits = 0;
        if bits.flag() {
            cache_bits = bits.read(4);
            if !(1..=11).contains(&cache_bits) {
                return None;
            }
        }
        let (mut tile_bits, mut map, mut count) = (0, Vec::new(), 1);
        let mut used = None;
        if top && bits.flag() {
            tile_bits = 2 + bits.read(3);
            map = image(bits, tiles(width, tile_bits), tiles(height, tile_bits))?;
            for tile in &mut map {
                *tile = *tile >> 8 & 0xffff;
                count = count.max(*tile as usize + 1);
            }
            if count > 1000 || count > width * height {
                let mut seen = vec![false; count];
                for &tile in &map {
                    seen[tile as usize] = true;
                }
                used = Some(seen);
            }
        }
        if bits.ended {
            return None;
        }
        let mut groups = Vec::with_capacity(count);
        for group in 0..count {
            let mut code = |kind: usize| {
                let cache = if kind == GREEN && cache_bits > 0 {
                    1 << cache_bits
                } else {
                    0
                };
                Code::load(bits, SYMBOLS[kind] + cache)
            };
            let codes = [
                code(GREEN)?,
                code(RED)?,
                code(BLUE)?,
                code(ALPHA)?,
                code(DISTANCE)?,
            ];
            let keep = used.as_ref().map_or(true, |used| used[group]);
            groups.push(keep.then_some(codes));
        }
        Some(Self {
            cache_bits,
            tile_bits,
            tiles: map,
            groups,
        })
    }

    fn group(&self, width: usize, x: usize, y: usize) -> &[Code; 5] {
        let tile = if self.tiles.is_empty() {
            0
        } else {
            let row = (y >> self.tile_bits) * tiles(width, self.tile_bits);
            self.tiles[row + (x >> self.tile_bits)]
        };
        let group = self.groups[tile as usize].as_ref();
        group.expect("the codes of every tile were kept")
    }

    /// `Is8bOptimizable`: only green has more than one value.
    fn is_gray(&self) -> bool {
        self.cache_bits == 0
            && self.groups.iter().flatten().all(|codes| {
                [RED, BLUE, ALPHA]
                    .iter()
                    .all(|&kind| matches!(codes[kind], Code::Single(_)))
            })
    }

    /// `DecodeImageData`, or `DecodeAlphaData` for `gray`: that one does not
    /// mind if the last symbol goes beyond the end of the data.
    fn pixels(&self, bits: &mut Bits, width: usize, height: usize, gray: bool) -> Option<Vec<u32>> {
        let mut out = vec![0_u32; width * height];
        let mut cache = vec![0_u32; 1 << self.cache_bits];
        let caches = self.cache_bits > 0;
        let slot =
            |pixel: u32| (pixel.wrapping_mul(0x1e35_a7bd) >> (32 - self.cache_bits)) as usize;
        let (mut at, mut x, mut y) = (0, 0, 0);
        let mask = if self.tiles.is_empty() {
            usize::MAX
        } else {
            (1 << self.tile_bits) - 1
        };
        let mut codes = self.group(width, 0, 0);
        while at < out.len() {
            if x & mask == 0 {
                codes = self.group(width, x, y);
            }
            bits.fill();
            let symbol = codes[GREEN].read(bits);
            if !gray && bits.is_over() {
                return None;
            }
            let length = if symbol < 256 {
                let red = codes[RED].read(bits);
                bits.fill();
                let blue = codes[BLUE].read(bits);
                let alpha = codes[ALPHA].read(bits);
                out[at] = (alpha << 24 | red << 16 | symbol << 8 | blue) as u32;
                1
            } else if symbol < SYMBOLS[GREEN] {
                let length = 1 + far(bits, symbol - 256);
                let distance = codes[DISTANCE].read(bits);
                bits.fill();
                let distance = back(width, 1 + far(bits, distance));
                if !gray && bits.is_over() {
                    return None;
                }
                if distance > at || length > out.len() - at {
                    return None;
                }
                for to in at..at + length {
                    out[to] = out[to - distance];
                }
                length
            } else {
                out[at] = cache[symbol - SYMBOLS[GREEN]];
                1
            };
            if caches {
                for &pixel in &out[at..at + length] {
                    cache[slot(pixel)] = pixel;
                }
            }
            at += length;
            x += length;
            if x >= width {
                y += x / width;
                x %= width;
            }
            if bits.is_over() && !(gray && at == out.len()) {
                return None;
            }
            if length > 1 && x & mask != 0 && at < out.len() {
                codes = self.group(width, x, y);
            }
        }
        Some(out)
    }
}

/// `GetCopyDistance` without the 1 it adds; lengths have the same form.
fn far(bits: &mut Bits, symbol: usize) -> usize {
    if symbol < 4 {
        return symbol;
    }
    let extra = (symbol - 2) >> 1;
    ((2 + (symbol & 1)) << extra) + bits.read(extra as u32) as usize
}

/// `PlaneCodeToDistance`
fn back(width: usize, code: usize) -> usize {
    match NEAR.get(code - 1) {
        Some(&place) => {
            let (rows, columns) = (usize::from(place >> 4), usize::from(place & 15));
            (rows * width + 8).saturating_sub(columns).max(1)
        }
        None => code - NEAR.len(),
    }
}

/// An image that helps to decode another one.
fn image(bits: &mut Bits, width: usize, height: usize) -> Option<Vec<u32>> {
    let codes = Codes::load(bits, width, height, false)?;
    codes.pixels(bits, width, height, false)
}

/// What is undone after the pixels are decoded, with the width of the image
/// before it was applied.
enum Transform {
    Predict { bits: u32, modes: Vec<u32> },
    Colors { bits: u32, factors: Vec<u32> },
    Green,
    Palette { bits: u32, colors: Vec<u32> },
}

struct Decoder<'a> {
    bits: Bits<'a>,
    transforms: Vec<(usize, Transform)>,
}

impl<'a> Decoder<'a> {
    /// `DecodeImageStream` for the image itself.
    fn run(bits: Bits<'a>, width: usize, height: usize, is_alpha: bool) -> Option<Vec<u32>> {
        let mut decoder = Self {
            bits,
            transforms: Vec::new(),
        };
        let (mut stored, mut seen) = (width, [false; 4]);
        while decoder.bits.flag() {
            let kind = decoder.bits.read(2) as usize;
            if std::mem::replace(&mut seen[kind], true) {
                return None;
            }
            let before = stored;
            let transform = decoder.transform(kind, &mut stored, height)?;
            decoder.transforms.push((before, transform));
        }
        let Self { bits, transforms } = &mut decoder;
        let codes = Codes::load(bits, stored, height, true)?;
        let gray = is_alpha
            && codes.is_gray()
            && matches!(transforms[..], [(_, Transform::Palette { .. })]);
        let mut pixels = codes.pixels(bits, stored, height, gray)?;
        for (width, transform) in transforms.iter().rev() {
            pixels = transform.undo(pixels, *width);
        }
        Some(pixels)
    }

    /// `ReadTransform`
    fn transform(&mut self, kind: usize, width: &mut usize, height: usize) -> Option<Transform> {
        Some(match kind {
            0 | 1 => {
                let bits = 2 + self.bits.read(3);
                let data = image(&mut self.bits, tiles(*width, bits), tiles(height, bits))?;
                if kind == 0 {
                    Transform::Predict { bits, modes: data }
                } else {
                    Transform::Colors {
                        bits,
                        factors: data,
                    }
                }
            }
            2 => Transform::Green,
            _ => {
                let count = self.bits.read(8) as usize + 1;
                let bits = match count {
                    17.. => 0,
                    5.. => 1,
                    3.. => 2,
                    _ => 3,
                };
                *width = tiles(*width, bits);
                let mut colors = image(&mut self.bits, count, 1)?;
                for i in 1..count {
                    colors[i] = add(colors[i], colors[i - 1]);
                }
                colors.resize(1 << (8 >> bits), 0);
                Transform::Palette { bits, colors }
            }
        })
    }
}

/// `VP8LAddPixels`: each of the four values by itself.
#[inline]
fn add(a: u32, b: u32) -> u32 {
    let alpha_green = (a & 0xff00_ff00).wrapping_add(b & 0xff00_ff00);
    let red_blue = (a & 0x00ff_00ff).wrapping_add(b & 0x00ff_00ff);
    alpha_green & 0xff00_ff00 | red_blue & 0x00ff_00ff
}

#[inline]
fn average(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xfefe_fefe) >> 1) + (a & b)
}

/// Combines the four values of each pixel.
#[inline]
fn each(a: u32, b: u32, c: u32, combine: impl Fn(i32, i32, i32) -> i32) -> u32 {
    let [a, b, c] = [a, b, c].map(u32::to_le_bytes);
    let value = |i: usize| combine(a[i].into(), b[i].into(), c[i].into()).clamp(0, 255) as u8;
    u32::from_le_bytes([value(0), value(1), value(2), value(3)])
}

/// `Select`: the one of `top` and `left` that is closer to their sum without
/// `corner`.
#[inline]
fn select(top: u32, left: u32, corner: u32) -> u32 {
    let [t, l, c] = [top, left, corner].map(u32::to_le_bytes);
    let difference: i32 = (0..4)
        .map(|i| {
            let [t, l, c] = [t[i], l[i], c[i]].map(i32::from);
            (l - c).abs() - (t - c).abs()
        })
        .sum();
    if difference <= 0 {
        top
    } else {
        left
    }
}

/// `PredictorInverseTransform`
fn predict(pixels: &mut [u32], width: usize, bits: u32, modes: &[u32]) {
    pixels[0] = add(pixels[0], BLACK);
    for x in 1..width {
        pixels[x] = add(pixels[x], pixels[x - 1]);
    }
    for y in 1..pixels.len() / width {
        let row = y * width;
        pixels[row] = add(pixels[row], pixels[row - width]);
        let modes = &modes[(y >> bits) * tiles(width, bits)..];
        let mut x = 1;
        for (tile, mode) in modes[..tiles(width, bits)].iter().enumerate() {
            let end = ((tile + 1) << bits).min(width);
            run(pixels, row + x..row + end, width, mode >> 8 & 15);
            x = end;
        }
    }
}

/// Adds the prediction to a part of a row.
fn run(pixels: &mut [u32], part: std::ops::Range<usize>, width: usize, mode: u32) {
    /// `f` gets the pixels to the left, above to the left, above, and above
    /// to the right.
    #[inline]
    fn with(
        pixels: &mut [u32],
        part: std::ops::Range<usize>,
        width: usize,
        f: impl Fn(u32, u32, u32, u32) -> u32,
    ) {
        for at in part {
            let above = at - width;
            let around = f(
                pixels[at - 1],
                pixels[above - 1],
                pixels[above],
                pixels[above + 1],
            );
            pixels[at] = add(pixels[at], around);
        }
    }
    match mode {
        1 => with(pixels, part, width, |l, _, _, _| l),
        2 => with(pixels, part, width, |_, _, t, _| t),
        3 => with(pixels, part, width, |_, _, _, tr| tr),
        4 => with(pixels, part, width, |_, tl, _, _| tl),
        5 => with(pixels, part, width, |l, _, t, tr| {
            average(average(l, tr), t)
        }),
        6 => with(pixels, part, width, |l, tl, _, _| average(l, tl)),
        7 => with(pixels, part, width, |l, _, t, _| average(l, t)),
        8 => with(pixels, part, width, |_, tl, t, _| average(tl, t)),
        9 => with(pixels, part, width, |_, _, t, tr| average(t, tr)),
        10 => with(pixels, part, width, |l, tl, t, tr| {
            average(average(l, tl), average(t, tr))
        }),
        11 => with(pixels, part, width, |l, tl, t, _| select(t, l, tl)),
        12 => with(pixels, part, width, |l, tl, t, _| {
            each(l, t, tl, |l, t, tl| l + t - tl)
        }),
        13 => with(pixels, part, width, |l, tl, t, _| {
            each(average(l, t), tl, 0, |a, tl, _| a + (a - tl) / 2)
        }),
        _ => with(pixels, part, width, |_, _, _, _| BLACK),
    }
}

/// `VP8LTransformColorInverse` for a pixel.
#[inline]
fn recolor(pixel: u32, factors: u32) -> u32 {
    let delta = |factor: u32, value: u32| (i32::from(factor as i8) * i32::from(value as i8)) >> 5;
    let green = pixel >> 8;
    let red = (pixel >> 16).wrapping_add_signed(delta(factors, green)) & 0xff;
    let blue = pixel
        .wrapping_add_signed(delta(factors >> 8, green))
        .wrapping_add_signed(delta(factors >> 16, red))
        & 0xff;
    pixel & 0xff00_ff00 | red << 16 | blue
}

impl Transform {
    /// `VP8LInverseTransform`
    fn undo(&self, mut pixels: Vec<u32>, width: usize) -> Vec<u32> {
        match self {
            Self::Predict { bits, modes } => predict(&mut pixels, width, *bits, modes),
            Self::Colors { bits, factors } => {
                for (y, row) in pixels.chunks_exact_mut(width).enumerate() {
                    let factors = &factors[(y >> bits) * tiles(width, *bits)..];
                    for (part, &factors) in row.chunks_mut(1 << bits).zip(factors) {
                        for pixel in part {
                            *pixel = recolor(*pixel, factors);
                        }
                    }
                }
            }
            Self::Green => {
                for pixel in &mut pixels {
                    let green = *pixel >> 8 & 0xff;
                    *pixel = add(*pixel, green << 16 | green);
                }
            }
            Self::Palette { bits, colors } => {
                let color = |index: u32| colors[index as usize];
                if *bits == 0 {
                    for pixel in &mut pixels {
                        *pixel = color(*pixel >> 8 & 0xff);
                    }
                    return pixels;
                }
                // Several indices share one pixel.
                let (count, size) = (1 << bits, 8 >> bits);
                let rows = pixels.chunks_exact(tiles(width, *bits));
                return rows
                    .flat_map(|row| {
                        let indices = row.iter().flat_map(|pixel| {
                            (0..count).map(move |i| pixel >> (8 + i * size) & ((1 << size) - 1))
                        });
                        indices.take(width).map(color)
                    })
                    .collect();
            }
        }
        pixels
    }
}

/// `VP8LGetInfo`: the size, and whether there is an alpha.
pub(super) fn features(data: &[u8]) -> Option<((u32, u32), bool)> {
    let head = data.get(..5)?;
    let bits = u32::from_le_bytes(head[1..].try_into().ok()?);
    if head[0] != MAGIC || bits >> 29 != 0 {
        return None;
    }
    let size = ((bits & 0x3fff) + 1, (bits >> 14 & 0x3fff) + 1);
    Some((size, bits >> 28 & 1 != 0))
}

/// Gives the picture to `put`, row by row.
pub(super) fn draw(data: &[u8], mut put: impl FnMut(usize, &[[u8; 4]])) -> Option<()> {
    let ((width, height), _) = features(data)?;
    let mut bits = Bits::new(data);
    bits.read(20);
    bits.read(20);
    let width = width as usize;
    let pixels = Decoder::run(bits, width, height as usize, false)?;
    let mut line = vec![[0; 4]; width];
    for (y, row) in pixels.chunks_exact(width).enumerate() {
        for (to, from) in line.iter_mut().zip(row) {
            let [blue, green, red, alpha] = from.to_le_bytes();
            *to = [red, green, blue, alpha];
        }
        put(y, &line);
    }
    Some(())
}

/// `VP8LDecodeAlphaImageStream`: a plane of alpha values is the green of an
/// image without its header.
pub(super) fn plane(data: &[u8], width: usize, height: usize) -> Option<Vec<u8>> {
    let pixels = Decoder::run(Bits::new(data), width, height, true)?;
    Some(pixels.into_iter().map(|pixel| (pixel >> 8) as u8).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_have_to_be_complete() {
        assert!(Code::new(&[0, 0, 0]).is_none());
        assert!(Code::new(&[1, 2]).is_none());
        assert!(Code::new(&[1, 1, 1]).is_none());
        assert!(matches!(Code::new(&[0, 0, 7]), Some(Code::Single(2))));
        assert!(Code::new(&[1, 1]).is_some());
        assert!(Code::new(&[16, 1]).is_none());
    }

    #[test]
    fn codes_longer_than_the_first_table() {
        // 0, 10, 110, …; the last two have 15 bits.
        let lengths: Vec<u8> = (1..=15).chain([15]).collect();
        let code = Code::new(&lengths).unwrap();
        for (symbol, &length) in lengths.iter().enumerate() {
            let ones = (1_u32 << symbol.min(15)) - 1;
            let data = [ones.to_le_bytes(), [0; 4], [0; 4]].concat();
            let mut bits = Bits::new(&data);
            assert_eq!(code.read(&mut bits), symbol);
            assert_eq!(bits.used, u32::from(length));
        }
    }

    #[test]
    fn short_data_goes_on_with_zeros() {
        let mut bits = Bits::new(&[0xff]);
        assert_eq!(bits.read(12), 0xff);
        assert_eq!((bits.read(24), bits.read(24)), (0, 0));
        assert!(!bits.is_over());
        bits.read(5);
        assert!(bits.is_over());
        assert_eq!(bits.read(5), 0);
    }

    #[test]
    fn distances() {
        // One row up, the same column.
        assert_eq!(back(100, 1), 100);
        // The pixel to the left.
        assert_eq!(back(100, 2), 1);
        // One row up and one column to the left, then to the right.
        assert_eq!((back(100, 3), back(100, 4)), (101, 99));
        // The narrowest image has nothing on the right.
        assert_eq!(back(1, 4), 1);
        assert_eq!(back(100, 121), 1);
    }

    #[test]
    fn pixels_are_added_by_channel() {
        assert_eq!(add(0xff01_80ff, 0x0201_8001), 0x0102_0000);
        assert_eq!(average(0xff00_0301, 0x0100_0104), 0x8000_0202);
        assert_eq!(select(0x10, 0x20, 0x10), 0x20);
        assert_eq!(each(0x10, 0xff, 0, |a, b, c| a + b - c), 0xff);
    }
}

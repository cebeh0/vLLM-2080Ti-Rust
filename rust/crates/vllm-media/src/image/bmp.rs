// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! BMP. Follows `PIL/BmpImagePlugin.py`, `RawDecode.c` and `Unpack.c` of
//! Pillow 13.0.0 (MIT-CMU license, Jeffrey A. Clark and contributors).

use super::file::{u16le, u32le, File, Raised};
use super::raster::{Colors, Mode, Raster};
use super::{truncated, Info, Reader};

const RAW: u32 = 0;
const RLE8: u32 = 1;
const RLE4: u32 = 2;
const BITFIELDS: u32 = 3;

/// How pixels are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Samples {
    Bit,
    Gray,
    Index1,
    Index4,
    Index8,
    Rgb555,
    Rgb565,
    /// Bytes per pixel, and where red, green, blue and alpha are in them.
    Bytes(usize, [usize; 4]),
}

impl Samples {
    fn bits(self) -> usize {
        match self {
            Self::Bit | Self::Index1 => 1,
            Self::Index4 => 4,
            Self::Gray | Self::Index8 => 8,
            Self::Rgb555 | Self::Rgb565 => 16,
            Self::Bytes(size, _) => 8 * size,
        }
    }

    fn unpack(self, to: &mut [u8], from: &[u8]) {
        let parts = |to: &mut [u8], bits: usize, scale: u8| {
            for (x, to) in to.iter_mut().enumerate() {
                let at = x * bits;
                *to = (from[at / 8] << (at % 8) >> (8 - bits)) * scale;
            }
        };
        let words = |to: &mut [u8], place: [(u32, u32); 3]| {
            for (to, from) in to.chunks_exact_mut(3).zip(from.chunks_exact(2)) {
                let word = u32::from(u16::from_le_bytes([from[0], from[1]]));
                for (to, (shift, most)) in to.iter_mut().zip(place) {
                    *to = ((word >> shift & most) * 255 / most) as u8;
                }
            }
        };
        match self {
            Self::Bit => parts(to, 1, 255),
            Self::Index1 => parts(to, 1, 1),
            Self::Index4 => parts(to, 4, 1),
            Self::Gray | Self::Index8 => to.copy_from_slice(&from[..to.len()]),
            Self::Rgb555 => words(to, [(10, 31), (5, 31), (0, 31)]),
            Self::Rgb565 => words(to, [(11, 31), (5, 63), (0, 31)]),
            Self::Bytes(size, order) => {
                let channels = if order[3] == NONE { 3 } else { 4 };
                for (to, from) in to.chunks_exact_mut(channels).zip(from.chunks_exact(size)) {
                    for (to, from_at) in to.iter_mut().zip(order) {
                        *to = from[from_at];
                    }
                }
            }
        }
    }
}

const NONE: usize = usize::MAX;
const BGR: Samples = Samples::Bytes(3, [2, 1, 0, NONE]);
const BGRX: Samples = Samples::Bytes(4, [2, 1, 0, NONE]);

/// The layouts of 32-bit pixels Pillow knows.
fn masked(masks: [u32; 4]) -> Option<(Mode, Samples)> {
    let (mode, order) = match masks {
        [0xff_0000, 0xff00, 0xff, 0] => (Mode::Rgb, [2, 1, 0, NONE]),
        [0xff00_0000, 0xff_0000, 0xff00, 0] => (Mode::Rgb, [3, 2, 1, NONE]),
        [0xff00_0000, 0xff00, 0xff, 0] => (Mode::Rgb, [3, 1, 0, NONE]),
        [0xff00_0000, 0xff_0000, 0xff00, 0xff] => (Mode::Rgba, [3, 2, 1, 0]),
        [0xff, 0xff00, 0xff_0000, 0xff00_0000] => (Mode::Rgba, [0, 1, 2, 3]),
        [0xff_0000, 0xff00, 0xff, 0xff00_0000] | [0, 0, 0, 0] => (Mode::Rgba, [2, 1, 0, 3]),
        [0xff00_0000, 0xff00, 0xff, 0xff_0000] => (Mode::Rgba, [3, 1, 0, 2]),
        _ => return None,
    };
    Some((mode, Samples::Bytes(4, order)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Coding {
    /// Bytes from one row to the next.
    Raw(usize),
    /// Run lengths; `true`: two pixels in a byte.
    Runs(bool),
}

pub(super) struct Bmp<'a> {
    file: File<'a>,
    size: (u32, u32),
    mode: Mode,
    samples: Samples,
    coding: Coding,
    from_top: bool,
    /// The palette and the bytes of each of its colors.
    palette: Option<(&'a [u8], usize)>,
    start: usize,
    raster: Option<Raster>,
    info: Info,
}

impl<'a> Bmp<'a> {
    pub(super) fn open(data: &'a [u8]) -> Result<Self, Raised> {
        let mut file = File::new(data);
        let offset = u32le(file.read(14), 10)?;
        let header_size = u32le(file.read(4), 0)?;
        let header = file.read_all((header_size as usize).saturating_sub(4))?;
        let word = |at| u16le(header, at).map(u32::from);
        let long = |at| u32le(header, at);
        let (width, height, bits, compression, mut colors, padding, from_top);
        let mut masks = [0; 4];
        match header_size {
            12 => {
                (width, height, bits) = (word(0)?, word(2)?, word(6)?);
                (compression, colors, padding, from_top) = (RAW, 0, 3, false);
            }
            40 | 52 | 56 | 64 | 108 | 124 => {
                from_top = header[7] == 0xff;
                let stored = long(4)?;
                (width, bits) = (long(0)?, word(10)?);
                height = if from_top {
                    stored.wrapping_neg()
                } else {
                    stored
                };
                (compression, colors, padding) = (long(12)?, u64::from(long(28)?), 4);
                if compression == BITFIELDS {
                    let count = if header_size >= 56 { 4 } else { 3 };
                    for (i, mask) in masks[..count].iter_mut().enumerate() {
                        *mask = if header_size >= 52 {
                            long(36 + 4 * i)?
                        } else {
                            u32le(file.read(4), 0)?
                        };
                    }
                }
            }
            _ => {
                return Err(Raised::os(format!(
                    "Unsupported BMP header type ({header_size})"
                )))
            }
        }
        let (mut mode, mut samples) = match bits {
            1 => (Mode::Palette, Samples::Index1),
            4 => (Mode::Palette, Samples::Index4),
            8 => (Mode::Palette, Samples::Index8),
            16 => (Mode::Rgb, Samples::Rgb555),
            24 => (Mode::Rgb, BGR),
            32 => (Mode::Rgb, BGRX),
            _ => return Err(Raised::os(format!("Unsupported BMP pixel depth ({bits})"))),
        };
        if colors == 0 {
            colors = 1 << bits;
        }
        let mut start = u64::from(offset);
        if start == 14 + u64::from(header_size) && bits <= 8 {
            start += padding as u64 * colors;
        }
        let row = ((width as usize * bits as usize + 31) >> 3) & !3;
        let coding = match compression {
            BITFIELDS => {
                let known = match (bits, masks) {
                    (32, masks) => masked(masks),
                    (24, [0xff_0000, 0xff00, 0xff, _]) => Some((Mode::Rgb, BGR)),
                    (16, [0xf800, 0x7e0, 0x1f, _]) => Some((Mode::Rgb, Samples::Rgb565)),
                    (16, [0x7c00, 0x3e0, 0x1f, _]) => Some((Mode::Rgb, Samples::Rgb555)),
                    _ => None,
                };
                (mode, samples) =
                    known.ok_or_else(|| Raised::os("Unsupported BMP bitfields layout"))?;
                Coding::Raw(row)
            }
            RAW => Coding::Raw(row),
            RLE8 | RLE4 => Coding::Runs(compression == RLE4),
            _ => {
                return Err(Raised::os(format!(
                    "Unsupported BMP compression ({compression})"
                )))
            }
        };
        let mut palette = None;
        if mode == Mode::Palette {
            if !(1..=65536).contains(&colors) {
                return Err(Raised::os(format!(
                    "Unsupported BMP Palette size ({colors})"
                )));
            }
            let entries = file.read(padding * colors as usize);
            let gray = (0..colors as usize).all(|i| {
                let value = if colors == 2 { i * 255 } else { i } as u8;
                let color = entries.get(i * padding..).unwrap_or(&[]);
                color.get(..3) == Some(&[value; 3])
            });
            if gray {
                // Pillow then takes the pixels for bits or bytes, whatever
                // their size is.
                (mode, samples) = if colors <= 2 {
                    (Mode::Bit, Samples::Bit)
                } else {
                    (Mode::Gray, Samples::Gray)
                };
            } else {
                palette = Some((entries, padding));
            }
        }
        if width == 0 || height == 0 {
            return Err(Raised::syntax("not identified by this driver"));
        }
        Ok(Self {
            start: match offset {
                0 if start == 0 => file.pos,
                _ => usize::try_from(start).unwrap_or(usize::MAX),
            },
            file,
            size: (width, height),
            mode,
            samples,
            coding,
            from_top,
            palette,
            raster: None,
            info: Info::default(),
        })
    }

    /// `BmpRleDecoder`: one byte per pixel
    fn runs(&mut self, halves: bool) -> Vec<u8> {
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let (length, file) = (width * height, &mut self.file);
        let mut data = Vec::new();
        let mut x = 0;
        while data.len() < length {
            let (Some(count), Some(byte)) = (file.byte(), file.byte()) else {
                break;
            };
            match (count, byte) {
                (0, 0) => {
                    data.resize(data.len().next_multiple_of(width), 0);
                    x = 0;
                }
                (0, 1) => break,
                (0, 2) => {
                    let &[right, up] = file.read(2) else {
                        break;
                    };
                    let skipped = usize::from(right) + usize::from(up) * width;
                    data.resize(length.min(data.len() + skipped), 0);
                    x = data.len() % width;
                }
                (0, _) => {
                    let count = usize::from(byte).min(length - data.len());
                    let stored = if halves { count.div_ceil(2) } else { count };
                    let bytes = file.read(stored);
                    if halves {
                        let pixels = bytes.iter().flat_map(|b| [b >> 4, b & 15]);
                        data.extend(pixels.take(count));
                    } else {
                        data.extend_from_slice(bytes);
                    }
                    if bytes.len() < stored || data.len() == length {
                        break;
                    }
                    x += usize::from(byte);
                    // Runs start at even places.
                    file.pos += file.pos % 2;
                }
                _ => {
                    // Not beyond the end of the row.
                    let count = usize::from(count).min(width.saturating_sub(x));
                    if halves {
                        let pair = [byte >> 4, byte & 15];
                        data.extend(pair.into_iter().cycle().take(count));
                    } else {
                        data.resize(data.len() + count, byte);
                    }
                    x += count;
                }
            }
        }
        data
    }
}

impl Reader for Bmp<'_> {
    fn size(&self) -> (u32, u32) {
        self.size
    }

    fn info(&self) -> &Info {
        &self.info
    }

    fn load(&mut self) -> Result<(), Raised> {
        if self.raster.is_some() {
            return Ok(());
        }
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let mut raster = Raster::new(self.mode, width, height);
        if let Some((palette, size)) = self.palette {
            raster.colors = Some(Box::new(Colors::new(palette, size, [2, 1, 0])?));
        }
        self.file.pos = self.start;
        let mut failed = false;
        match self.coding {
            Coding::Runs(halves) => {
                let data = self.runs(halves);
                let samples = match self.mode {
                    Mode::Gray => Samples::Gray,
                    Mode::Palette => Samples::Index8,
                    _ => return Err(Raised::value("unknown raw mode for given image mode")),
                };
                if unpack_rows(&data, width, samples, self.from_top, &mut raster).is_some() {
                    return Err(Raised::value("not enough image data"));
                }
            }
            Coding::Raw(row) => {
                let data = self.file.data.get(self.start..).unwrap_or(&[]);
                // The decoder looks at the length of a row once it has data.
                if data.is_empty() {
                    return Err(truncated(0));
                }
                failed = row < (width * self.samples.bits()).div_ceil(8);
                if !failed {
                    let left = unpack_rows(data, row, self.samples, self.from_top, &mut raster);
                    if let Some(left) = left {
                        return Err(truncated(left));
                    }
                }
            }
        }
        self.raster = Some(raster);
        if failed {
            return Err(Raised::os("bad configuration when reading image file"));
        }
        Ok(())
    }

    fn into_parts(self: Box<Self>) -> (Raster, Info) {
        let raster = self
            .raster
            .unwrap_or_else(|| Raster::new(Mode::Rgb, self.size.0 as usize, self.size.1 as usize));
        (raster, self.info)
    }
}

/// `ImagingRawDecode`: the bytes left over if there are too few of them.
fn unpack_rows(
    data: &[u8],
    stride: usize,
    samples: Samples,
    from_top: bool,
    image: &mut Raster,
) -> Option<usize> {
    let size = (image.width * samples.bits()).div_ceil(8);
    let mut at = 0;
    for i in 0..image.height {
        if i > 0 {
            if data.len() - at < stride - size {
                return Some(data.len() - at);
            }
            at += stride - size;
        }
        let Some(row) = data.get(at..at + size) else {
            return Some(data.len() - at);
        };
        let y = if from_top { i } else { image.height - 1 - i };
        samples.unpack(image.row(y), row);
        at += size;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_samples() {
        let unpack = |samples: Samples, size: usize, from: &[u8]| {
            let mut to = vec![0; size];
            samples.unpack(&mut to, from);
            to
        };
        assert_eq!(unpack(Samples::Bit, 3, &[0b1010_0000]), [255, 0, 255]);
        assert_eq!(unpack(Samples::Index4, 3, &[0x12, 0x30]), [1, 2, 3]);
        assert_eq!(unpack(Samples::Rgb565, 3, &[0xff, 0x07]), [0, 255, 255]);
        assert_eq!(unpack(Samples::Rgb555, 3, &[0x21, 0x04]), [8, 8, 8]);
        assert_eq!(unpack(BGRX, 3, &[1, 2, 3, 4]), [3, 2, 1]);
    }

    /// A row of eight gray pixels of 4 bits has 4 bytes, and Pillow wants 8. Its
    /// decoder says so once there is data.
    #[test]
    fn nothing_at_the_offset_comes_before_short_rows() {
        let image = |offset: u32| {
            let mut file = b"BM\0\0\0\0\0\0\0\0".to_vec();
            file.extend(offset.to_le_bytes());
            for number in [40_u32, 8, 1, 1 | 4 << 16, 0, 0, 0, 0, 0, 0] {
                file.extend(number.to_le_bytes());
            }
            file.extend((0..16).flat_map(|gray| [gray, gray, gray, 0]));
            file.extend([0x12, 0x34, 0, 0]);
            file
        };
        let load = |file: &[u8]| Bmp::open(file).unwrap().load();
        let short = Raised::os("bad configuration when reading image file");
        assert_eq!(load(&image(118)), Err(short));
        assert_eq!(load(&image(122)), Err(truncated(0)));
        assert_eq!(load(&image(5000)), Err(truncated(0)));
    }

    #[test]
    fn missing_rows_leave_bytes() {
        let mut image = Raster::new(Mode::Gray, 3, 2);
        let unpack =
            |image: &mut Raster, data: &[u8]| unpack_rows(data, 4, Samples::Gray, false, image);
        assert_eq!(unpack(&mut image, &[1, 2, 3, 0, 4, 5, 6]), None);
        assert_eq!(image.data, [4, 5, 6, 1, 2, 3]);
        assert_eq!(unpack(&mut image, &[1, 2, 3, 0, 4, 5]), Some(2));
        assert_eq!(unpack(&mut image, &[1, 2, 3]), Some(0));
        assert_eq!(unpack(&mut image, &[1]), Some(1));
    }
}

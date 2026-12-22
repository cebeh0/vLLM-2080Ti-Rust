// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! PNG. Follows `PIL/PngImagePlugin.py`, `ZipDecode.c` and `Unpack.c` of
//! Pillow 13.0.0 (MIT-CMU license, Jeffrey A. Clark and contributors).

use super::exif::Xmp;
use super::file::{repr, u16be, u32be, File, Raised};
use super::inflate::{unpack, Inflate, Status, Unpacked};
use super::raster::{Colors, Mode, Raster, Transparency};
use super::{truncated, Info, Reader, BLOCK};

pub(super) const MAGIC: &[u8] = b"\x89PNG\r\n\x1a\n";

/// The most a compressed text or color profile may unpack to, and the most
/// memory for all texts.
const MAX_TEXT: usize = 1024 * 1024;
const MAX_TEXT_MEMORY: usize = 64 * MAX_TEXT;

/// How the samples of a row become pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Samples {
    Bit,
    Gray2,
    Gray4,
    Gray16,
    Index1,
    Index2,
    Index4,
    /// As they are.
    Same,
    /// The high bytes of 16-bit samples.
    High,
    /// Gray and alpha, both 16 bits, to RGBA.
    GrayAlpha16,
}

fn layout(depth: u8, color: u8) -> Option<(Mode, Samples)> {
    Some(match (depth, color) {
        (1, 0) => (Mode::Bit, Samples::Bit),
        (2, 0) => (Mode::Gray, Samples::Gray2),
        (4, 0) => (Mode::Gray, Samples::Gray4),
        (8, 0) => (Mode::Gray, Samples::Same),
        (16, 0) => (Mode::Gray16, Samples::Gray16),
        (8, 2) => (Mode::Rgb, Samples::Same),
        (16, 2) => (Mode::Rgb, Samples::High),
        (1, 3) => (Mode::Palette, Samples::Index1),
        (2, 3) => (Mode::Palette, Samples::Index2),
        (4, 3) => (Mode::Palette, Samples::Index4),
        (8, 3) => (Mode::Palette, Samples::Same),
        (8, 4) => (Mode::GrayAlpha, Samples::Same),
        (16, 4) => (Mode::Rgba, Samples::GrayAlpha16),
        (8, 6) => (Mode::Rgba, Samples::Same),
        (16, 6) => (Mode::Rgba, Samples::High),
        _ => return None,
    })
}

impl Samples {
    /// Bits of a pixel in the file.
    fn bits(self, mode: Mode) -> usize {
        match self {
            Self::Bit | Self::Index1 => 1,
            Self::Gray2 | Self::Index2 => 2,
            Self::Gray4 | Self::Index4 => 4,
            Self::Gray16 => 16,
            Self::Same => 8 * mode.bytes(),
            Self::High => 16 * mode.bytes(),
            Self::GrayAlpha16 => 32,
        }
    }

    /// One pixel, whose first bit is the high bit of `from`.
    fn put(self, to: &mut [u8], from: &[u8]) {
        match self {
            Self::Bit => to[0] = if from[0] >> 7 == 1 { 255 } else { 0 },
            Self::Gray2 => to[0] = (from[0] >> 6) * 0x55,
            Self::Gray4 => to[0] = (from[0] >> 4) * 0x11,
            Self::Index1 => to[0] = from[0] >> 7,
            Self::Index2 => to[0] = from[0] >> 6,
            Self::Index4 => to[0] = from[0] >> 4,
            Self::Gray16 => to.copy_from_slice(&[from[1], from[0]]),
            Self::Same => to.copy_from_slice(from),
            Self::High => {
                for (to, from) in to.iter_mut().zip(from.chunks_exact(2)) {
                    *to = from[0];
                }
            }
            Self::GrayAlpha16 => to.copy_from_slice(&[from[0], from[0], from[0], from[2]]),
        }
    }
}

/// Rows and columns of the seven passes of an interlaced image: first and
/// step.
const PASSES: [([usize; 2], [usize; 2]); 7] = [
    ([0, 8], [0, 8]),
    ([0, 8], [4, 8]),
    ([4, 8], [0, 4]),
    ([0, 4], [2, 4]),
    ([2, 4], [0, 2]),
    ([0, 2], [1, 2]),
    ([1, 2], [0, 1]),
];

/// `ImagingZipDecode`
struct Rows {
    inflate: Inflate,
    samples: Samples,
    bits: usize,
    /// Left, top, width and height of the part of the image that is stored.
    area: [usize; 4],
    pass: Option<usize>,
    y: usize,
    /// The filter and the bytes of a row.
    row: Vec<u8>,
    filled: usize,
    previous: Vec<u8>,
}

/// What `decode` returns to `ImageFile.load`.
enum Decoded {
    More,
    Finished,
    /// `err_code < 0`
    Failed,
}

impl Rows {
    fn new(mode: Mode, samples: Samples, area: [usize; 4], interlaced: bool) -> Self {
        let bits = samples.bits(mode);
        let bytes = (bits * area[2]).div_ceil(8);
        Self {
            inflate: Inflate::new(),
            samples,
            bits,
            area,
            pass: interlaced.then_some(0),
            y: 0,
            row: vec![0; bytes + 1],
            filled: 0,
            previous: vec![0; bytes + 1],
        }
    }

    /// Bytes of a row, and pixels of it, in the current pass.
    fn length(&self) -> (usize, usize) {
        let pixels = match self.pass {
            Some(pass) => {
                let [start, step] = PASSES[pass].1;
                (self.area[2] + step - 1 - start) / step
            }
            None => self.area[2],
        };
        ((pixels * self.bits).div_ceil(8), pixels)
    }

    fn decode(&mut self, mut data: &[u8], image: &mut Raster) -> Decoded {
        let height = self.area[3];
        let (mut length, mut pixels) = self.length();
        while !data.is_empty() {
            let (written, status) = self
                .inflate
                .run(&mut data, &mut self.row[self.filled..=length]);
            if status == Status::Error {
                return Decoded::Failed;
            }
            self.filled += written;
            if self.filled <= length {
                break;
            }
            if !self.unfilter(length) {
                return Decoded::Failed;
            }
            self.store(pixels, image);
            if let Some(pass) = &mut self.pass {
                self.y += PASSES[*pass].0[1];
                while self.y >= height || length == 0 {
                    if *pass == 6 {
                        self.y = height;
                        break;
                    }
                    *pass += 1;
                    self.y = PASSES[*pass].0[0];
                    let [start, step] = PASSES[*pass].1;
                    pixels = (self.area[2] + step - 1 - start) / step;
                    length = (pixels * self.bits).div_ceil(8);
                    // A pass starts without a row above it.
                    self.row.fill(0);
                }
            } else {
                self.y += 1;
            }
            self.filled = 0;
            if self.y >= height || status == Status::End {
                return Decoded::Finished;
            }
            std::mem::swap(&mut self.row, &mut self.previous);
        }
        Decoded::More
    }

    /// Takes the prediction of the row back; `false`: no such filter.
    fn unfilter(&mut self, length: usize) -> bool {
        let size = self.bits.div_ceil(8);
        let (filter, row) = (self.row[0], &mut self.row[1..=length]);
        let up = &self.previous[1..=length];
        match filter {
            0 => {}
            1 => {
                for i in size..length {
                    row[i] = row[i].wrapping_add(row[i - size]);
                }
            }
            2 => {
                for (value, up) in row.iter_mut().zip(up) {
                    *value = value.wrapping_add(*up);
                }
            }
            3 => {
                for i in 0..length {
                    let left = if i < size {
                        0
                    } else {
                        u16::from(row[i - size])
                    };
                    let average = (left + u16::from(up[i])) / 2;
                    row[i] = row[i].wrapping_add(average as u8);
                }
            }
            4 => {
                for i in 0..length {
                    let (a, c) = if i < size {
                        (0, 0)
                    } else {
                        (i16::from(row[i - size]), i16::from(up[i - size]))
                    };
                    let b = i16::from(up[i]);
                    let (pa, pb, pc) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
                    let nearest = if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    };
                    row[i] = row[i].wrapping_add(nearest as u8);
                }
            }
            _ => return false,
        }
        true
    }

    fn store(&self, pixels: usize, image: &mut Raster) {
        let size = image.mode.bytes();
        // Pillow puts the passes of an interlaced frame at the origin.
        let ([first, step], left, top) = match self.pass {
            Some(pass) => (PASSES[pass].1, 0, 0),
            None => ([0, 1], self.area[0], self.area[1]),
        };
        let to = &mut image.row(self.y + top)[(left + first) * size..];
        let from = &self.row[1..];
        if step == 1 && self.samples == Samples::Same {
            to[..pixels * size].copy_from_slice(&from[..pixels * size]);
            return;
        }
        for (x, to) in to.chunks_mut(step * size).take(pixels).enumerate() {
            let to = &mut to[..size];
            if self.bits < 8 {
                let at = x * self.bits;
                self.samples.put(to, &[from[at / 8] << (at % 8)]);
            } else {
                let bytes = self.bits / 8;
                self.samples.put(to, &from[x * bytes..(x + 1) * bytes]);
            }
        }
    }
}

type Name = [u8; 4];

/// `info["bbox"]`: where the frame of an animation goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Frame {
    Area([u32; 4]),
    /// A text chunk of this name.
    Text,
}

/// What handling a chunk comes to.
enum Chunk<'a> {
    Read(&'a [u8]),
    /// `EOFError`: image data or the end
    Stop,
    /// `AttributeError`: not known
    Unknown,
}

pub(super) struct Png<'a> {
    file: File<'a>,
    /// A chunk that was read ahead: its name, place and length.
    queue: Option<(Name, usize, usize)>,
    size: (u32, u32),
    layout: Option<(Mode, Samples)>,
    palette: Option<&'a [u8]>,
    interlaced: bool,
    frame: Option<Frame>,
    default_image: bool,
    frames: Option<u32>,
    sequence: Option<u32>,
    text_memory: usize,
    info: Info,
    /// Where the image data is and what part of the image it is; `None` once
    /// the image counts as loaded.
    tile: Option<(Frame, usize)>,
    first_length: usize,
    /// What is left of the current chunk of image data.
    left: usize,
    animated: bool,
    interlace_arguments: usize,
    raster: Option<Raster>,
}

impl<'a> Png<'a> {
    pub(super) fn open(data: &'a [u8]) -> Result<Self, Raised> {
        let mut png = Self {
            file: File::new(data),
            queue: None,
            size: (0, 0),
            layout: None,
            palette: None,
            interlaced: false,
            frame: None,
            default_image: false,
            frames: None,
            sequence: None,
            text_memory: 0,
            info: Info::default(),
            tile: None,
            first_length: 0,
            left: 0,
            animated: false,
            interlace_arguments: 0,
            raster: None,
        };
        png.file.read(MAGIC.len());
        loop {
            let (name, pos, length) = png.next_chunk()?;
            let content = match png.chunk(name, pos, length)? {
                Chunk::Read(content) => content,
                Chunk::Unknown => png.file.read_all(length)?,
                Chunk::Stop => {
                    png.first_length = if &name == b"fdAT" { length - 4 } else { length };
                    break;
                }
            };
            png.check(name, content)?;
        }
        let frames = u64::from(png.frames.unwrap_or(1));
        png.animated = frames + u64::from(png.frames.is_some() && png.default_image) > 1;
        if png.layout.is_none() || png.size.0 == 0 || png.size.1 == 0 {
            return Err(Raised::syntax("not identified by this driver"));
        }
        Ok(png)
    }

    /// `ChunkStream.read`
    fn next_chunk(&mut self) -> Result<(Name, usize, usize), Raised> {
        let (name, pos, length) = match self.queue.take() {
            Some(chunk) => {
                self.file.pos = chunk.1;
                chunk
            }
            None => {
                let head = self.file.read(8);
                let length = u32be(head, 0)? as usize;
                match head[4..].try_into() {
                    Ok(name) => (name, self.file.pos, length),
                    Err(_) => return Err(broken_name(&head[4..])),
                }
            }
        };
        if !name.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'_') {
            return Err(broken_name(&name));
        }
        Ok((name, pos, length))
    }

    /// `ChunkStream.crc`
    fn check(&mut self, name: Name, content: &[u8]) -> Result<(), Raised> {
        let want = u32be(self.file.read(4), 0)
            .map_err(|_| Raised::syntax("broken PNG file (incomplete checksum)"))?;
        if crc32(&name, content) != want {
            return Err(Raised::syntax("broken PNG file (bad header checksum)"));
        }
        Ok(())
    }

    /// `ChunkStream.call`
    fn chunk(&mut self, name: Name, pos: usize, length: usize) -> Result<Chunk<'a>, Raised> {
        match &name {
            b"IEND" => return Ok(Chunk::Stop),
            b"IDAT" => return Ok(self.image_data(pos)),
            b"fdAT" => {
                if length < 4 {
                    return Err(Raised::value("APNG contains truncated fDAT chunk"));
                }
                let number = u32be(self.file.read_all(4)?, 0)?;
                self.count(number, true)?;
                return Ok(self.image_data(pos + 4));
            }
            b"iCCP" | b"IHDR" | b"PLTE" | b"tRNS" | b"gAMA" | b"cHRM" | b"sRGB" | b"pHYs"
            | b"tEXt" | b"zTXt" | b"iTXt" | b"eXIf" | b"acTL" | b"fcTL" => {}
            _ => return Ok(Chunk::Unknown),
        }
        let s = self.file.read_all(length)?;
        let at_least = |least: usize, text: &str| {
            if length < least {
                Err(Raised::value(text))
            } else {
                Ok(())
            }
        };
        match &name {
            b"iCCP" => color_profile(s)?,
            b"IHDR" => {
                at_least(13, "Truncated IHDR chunk")?;
                self.size = (u32be(s, 0)?, u32be(s, 4)?);
                self.layout = layout(s[8], s[9]).or(self.layout);
                self.interlaced |= s[12] != 0;
                if s[11] != 0 {
                    return Err(Raised::syntax("unknown filter category"));
                }
            }
            b"PLTE" => {
                if self.mode() == Some(Mode::Palette) {
                    self.palette = Some(s);
                }
            }
            b"tRNS" => {
                let transparency = match self.mode() {
                    Some(Mode::Palette) => Some(palette_transparency(s)),
                    Some(Mode::Bit | Mode::Gray | Mode::Gray16) => {
                        at_least(2, "Truncated tRNS chunk")?;
                        let value = u32::from(u16be(s, 0)?);
                        Some(Transparency::Value(match self.mode() {
                            Some(Mode::Bit) if value != 0 => 255,
                            _ => value,
                        }))
                    }
                    Some(Mode::Rgb) => {
                        at_least(6, "Truncated tRNS chunk")?;
                        let [r, g, b] = [u16be(s, 0)?, u16be(s, 2)?, u16be(s, 4)?];
                        Some(Transparency::Color([r, g, b].map(u32::from)))
                    }
                    _ => None,
                };
                if transparency.is_some() {
                    self.info.transparency = transparency;
                }
            }
            b"gAMA" => at_least(4, "Truncated gAMA chunk")?,
            b"cHRM" => at_least(32, "Truncated cHRM chunk")?,
            b"sRGB" => at_least(1, "Truncated sRGB chunk")?,
            b"pHYs" => at_least(9, "Truncated pHYs chunk")?,
            b"tEXt" => {
                let (key, value) = split(s).unwrap_or((s, b""));
                if key == b"exif" {
                    self.info.notes.exif = Some(value.to_vec());
                    self.count_text(value.len())?;
                } else if !key.is_empty() {
                    self.text(key, latin1(value))?;
                }
            }
            b"zTXt" => {
                let (key, value) = split(s).unwrap_or((s, b""));
                if let Some(method @ 1..) = value.first() {
                    return Err(Raised::syntax(format!(
                        "Unknown compression method {method} in zTXt chunk"
                    )));
                }
                let value = match unpack(value.get(1..).unwrap_or(b""), MAX_TEXT) {
                    Unpacked::Data(value) => value,
                    Unpacked::Error => Vec::new(),
                    Unpacked::TooLarge => return Err(too_large()),
                };
                if !key.is_empty() {
                    self.text(key, latin1(&value))?;
                }
            }
            b"iTXt" => self.international_text(s)?,
            b"eXIf" => self.info.notes.exif = Some([b"Exif\0\0", s].concat()),
            b"acTL" => {
                at_least(8, "APNG contains truncated acTL chunk")?;
                let frames = u32be(s, 0)?;
                if self.frames.is_some() {
                    self.frames = None;
                } else if (1..=0x8000_0000).contains(&frames) {
                    self.frames = Some(frames);
                }
            }
            b"fcTL" => {
                at_least(26, "APNG contains truncated fcTL chunk")?;
                self.count(u32be(s, 0)?, false)?;
                let [width, height, x, y] =
                    [u32be(s, 4)?, u32be(s, 8)?, u32be(s, 12)?, u32be(s, 16)?];
                let end = |start: u32, length: u32, limit: u32| {
                    let end = start.checked_add(length).filter(|&end| end <= limit);
                    end.ok_or_else(|| Raised::syntax("APNG contains invalid frames"))
                };
                let (right, bottom) = (end(x, width, self.size.0)?, end(y, height, self.size.1)?);
                self.frame = Some(Frame::Area([x, y, right, bottom]));
            }
            _ => {}
        }
        Ok(Chunk::Read(s))
    }

    fn mode(&self) -> Option<Mode> {
        self.layout.map(|(mode, _)| mode)
    }

    /// `chunk_IDAT`
    fn image_data(&mut self, pos: usize) -> Chunk<'a> {
        let frame = self.frame.unwrap_or_else(|| {
            self.default_image |= self.frames.is_some();
            Frame::Area([0, 0, self.size.0, self.size.1])
        });
        if self.layout.is_none() {
            return Chunk::Unknown;
        }
        if self.raster.is_none() {
            self.tile = Some((frame, pos));
        }
        Chunk::Stop
    }

    /// The numbers of the chunks of an animation follow each other.
    fn count(&mut self, number: u32, data: bool) -> Result<(), Raised> {
        let follows = match self.sequence {
            Some(last) => last.checked_add(1) == Some(number),
            // Data before any frame: Pillow compares with `None`.
            None => number == 0 && !data,
        };
        if !follows {
            return Err(Raised::syntax("APNG contains frame sequence errors"));
        }
        self.sequence = Some(number);
        Ok(())
    }

    fn count_text(&mut self, length: usize) -> Result<(), Raised> {
        self.text_memory += length;
        if self.text_memory > MAX_TEXT_MEMORY {
            return Err(Raised::value(format!(
                "Too much memory used in text chunks: {}>MAX_TEXT_MEMORY",
                self.text_memory
            )));
        }
        Ok(())
    }

    /// `im_info[key] = value`: texts share the names of Pillow's own entries.
    fn text(&mut self, key: &[u8], value: String) -> Result<(), Raised> {
        let length = value.chars().count();
        let notes = &mut self.info.notes;
        match key {
            // Text instead of bytes is no EXIF block.
            b"exif" => notes.exif = Some(b"text".to_vec()),
            b"Raw profile type exif" => notes.raw_profile = Some(value),
            b"XML:com.adobe.xmp" => notes.xmp_text = Some(value),
            b"xmp" => {
                notes.xmp = Some(Xmp::Text {
                    empty: value.is_empty(),
                });
            }
            b"transparency" => self.info.transparency = Some(Transparency::Text(length)),
            b"interlace" => self.interlaced = !value.is_empty(),
            b"bbox" => self.frame = Some(Frame::Text),
            b"default_image" => self.default_image = !value.is_empty(),
            _ => {}
        }
        self.count_text(length)
    }

    /// `chunk_iTXt`
    fn international_text(&mut self, s: &[u8]) -> Result<(), Raised> {
        let Some((key, rest)) = split(s) else {
            return Ok(());
        };
        let &[packed, method, ref rest @ ..] = rest else {
            return Ok(());
        };
        let Some((language, (translated, value))) =
            split(rest).and_then(|(language, rest)| Some((language, split(rest)?)))
        else {
            return Ok(());
        };
        let value = match (packed, method) {
            (0, _) => value.to_vec(),
            (_, 0) => match unpack(value, MAX_TEXT) {
                Unpacked::Data(value) => value,
                Unpacked::Error => return Ok(()),
                Unpacked::TooLarge => return Err(too_large()),
            },
            _ => return Ok(()),
        };
        if key == b"XML:com.adobe.xmp" {
            self.info.notes.xmp = Some(Xmp::Bytes(value.clone()));
        }
        let names = [language, translated].map(std::str::from_utf8);
        match (names, String::from_utf8(value)) {
            ([Ok(_), Ok(_)], Ok(value)) => self.text(key, value),
            _ => Ok(()),
        }
    }

    /// `load_read`: more image data, empty after the last of it.
    fn image_bytes(&mut self) -> Result<&'a [u8], Raised> {
        while self.left == 0 {
            self.file.read(4);
            let (name, pos, length) = self.next_chunk()?;
            match &name {
                b"IDAT" | b"DDAT" => self.left = length,
                b"fdAT" => {
                    self.chunk(name, pos, length)?;
                    self.left = length - 4;
                }
                _ => {
                    self.queue = Some((name, pos, length));
                    return Ok(&[]);
                }
            }
        }
        let size = self.left.min(BLOCK);
        self.left -= size;
        Ok(self.file.read(size))
    }

    /// `load_end`: the chunks behind the image data
    fn finish(&mut self) -> Result<(), Raised> {
        self.file.read(self.left);
        loop {
            self.file.read(4);
            let (name, pos, length) = match self.next_chunk() {
                Ok(chunk) => chunk,
                Err(_) => return Ok(()),
            };
            if &name == b"IEND" || (&name == b"fcTL" && self.animated) {
                return Ok(());
            }
            match self.chunk(name, pos, length)? {
                Chunk::Read(_) => {}
                Chunk::Stop if &name == b"fdAT" => {
                    self.file.read_all(length - 4)?;
                }
                Chunk::Stop | Chunk::Unknown => {
                    self.file.read_all(length)?;
                }
            }
        }
    }
}

impl Reader for Png<'_> {
    fn size(&self) -> (u32, u32) {
        self.size
    }

    fn info(&self) -> &Info {
        &self.info
    }

    fn load(&mut self) -> Result<(), Raised> {
        let Some((frame, pos)) = self.tile else {
            return match self.raster {
                Some(_) => Ok(()),
                None => Err(Raised::os("cannot load this image")),
            };
        };
        let Some((mode, samples)) = self.layout else {
            return Err(Raised::syntax("not identified by this driver"));
        };
        if self.interlaced {
            self.interlace_arguments += 1;
        }
        self.left = self.first_length;
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let mut raster = Raster::new(mode, width, height);
        if let Some(palette) = self.palette {
            raster.colors = Some(Box::new(Colors::new(palette, 3, [0, 1, 2])?));
        }
        self.file.pos = pos;
        if self.interlace_arguments > 1 {
            return Err(Raised::Type(format!(
                "function takes at most 3 arguments ({} given)",
                2 + self.interlace_arguments
            )));
        }
        let area = match frame {
            Frame::Area([0, _, 0, _]) => [0, 0, width, height],
            Frame::Area([left, top, right, bottom]) if left < right && top < bottom => {
                [left, top, right - left, bottom - top].map(|v| v as usize)
            }
            Frame::Area(_) => return Err(Raised::value("tile cannot extend outside image")),
            Frame::Text => return Err(Raised::Type("argument 2 must be a sequence".into())),
        };
        let mut rows = Rows::new(mode, samples, area, self.interlaced);
        let failed = loop {
            let part = self.image_bytes().map_err(|raised| match raised {
                Raised::Struct => Raised::os("image file is truncated"),
                other => other,
            })?;
            if part.is_empty() {
                return Err(truncated(0));
            }
            match rows.decode(part, &mut raster) {
                Decoded::More => {}
                Decoded::Finished => break false,
                Decoded::Failed => break true,
            }
        };
        self.tile = None;
        self.raster = Some(raster);
        self.finish()?;
        if failed {
            return Err(Raised::os("broken data stream when reading image file"));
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

fn broken_name(name: &[u8]) -> Raised {
    Raised::syntax(format!("broken PNG file (chunk {})", repr(name)))
}

fn too_large() -> Raised {
    Raised::value("Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK")
}

fn latin1(text: &[u8]) -> String {
    text.iter().copied().map(char::from).collect()
}

fn split(text: &[u8]) -> Option<(&[u8], &[u8])> {
    let at = text.iter().position(|&b| b == 0)?;
    Some((&text[..at], &text[at + 1..]))
}

/// `chunk_iCCP`: only its errors matter.
fn color_profile(s: &[u8]) -> Result<(), Raised> {
    let start = s.iter().position(|&b| b == 0).map_or(0, |at| at + 1);
    match s.get(start) {
        None => return Err(Raised::Index),
        Some(0) => {}
        Some(method) => {
            return Err(Raised::syntax(format!(
                "Unknown compression method {method} in iCCP chunk"
            )))
        }
    }
    match unpack(&s[start + 1..], MAX_TEXT) {
        Unpacked::TooLarge => Err(too_large()),
        Unpacked::Data(_) | Unpacked::Error => Ok(()),
    }
}

/// A single transparent color among opaque ones is kept as its index:
/// `^\xff*\x00\xff*$`, where `$` also stands before a final newline.
fn palette_transparency(s: &[u8]) -> Transparency {
    let body = s.strip_suffix(b"\n").unwrap_or(s);
    if let Some(at) = body.iter().position(|&b| b != 255) {
        if body[at] == 0 && body[at + 1..].iter().all(|&b| b == 255) {
            return Transparency::Value(at as u32);
        }
    }
    Transparency::Alphas(s.to_vec())
}

fn crc32(name: &[u8], content: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut value = i as u32;
            let mut bit = 0;
            while bit < 8 {
                value = if value & 1 == 1 {
                    value >> 1 ^ 0xedb8_8320
                } else {
                    value >> 1
                };
                bit += 1;
            }
            table[i] = value;
            i += 1;
        }
        table
    };
    let step = |crc: u32, &byte: &u8| crc >> 8 ^ TABLE[usize::from(crc as u8 ^ byte)];
    !name.iter().chain(content).fold(!0, step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksums() {
        assert_eq!(crc32(b"IEND", b""), 0xae42_6082);
    }

    #[test]
    fn one_transparent_color() {
        let value = |s: &[u8]| palette_transparency(s);
        assert_eq!(value(b"\xff\xff\0\xff"), Transparency::Value(2));
        assert_eq!(value(b"\0"), Transparency::Value(0));
        assert_eq!(value(b"\0\n"), Transparency::Value(0));
        assert_eq!(value(b"\0\0"), Transparency::Alphas(vec![0, 0]));
        assert_eq!(value(b"\xff"), Transparency::Alphas(vec![255]));
        assert_eq!(value(b""), Transparency::Alphas(vec![]));
    }

    #[test]
    fn passes_of_a_small_image() {
        let rows = |pass| {
            let area = [0, 0, 3, 1];
            let mut rows = Rows::new(Mode::Gray, Samples::Same, area, true);
            rows.pass = Some(pass);
            rows.length()
        };
        assert_eq!(rows(0), (1, 1));
        assert_eq!(rows(1), (0, 0));
        assert_eq!(rows(3), (1, 1));
        assert_eq!(rows(5), (1, 1));
        assert_eq!(rows(6), (3, 3));
    }
}

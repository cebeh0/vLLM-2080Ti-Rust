// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! GIF, the first picture of the file. Follows `PIL/GifImagePlugin.py` and
//! `GifDecode.c` of Pillow 13.0.0 (MIT-CMU license, Jeffrey A. Clark and
//! contributors).

use super::file::{u16le, File, Raised};
use super::raster::{Colors, Mode, Raster, Transparency};
use super::{check_pixels, truncated, Info, Reader, BLOCK};

/// Size of the table of codes and of the longest string.
const TABLE: usize = 4096;
const TABLE_BITS: u32 = 12;

/// `_is_palette_needed`: whether the colors are something else than the gray
/// value of their index.
fn has_colors(palette: &[u8]) -> Result<bool, Raised> {
    for (i, color) in palette.chunks(3).enumerate() {
        for channel in 0..3 {
            let value = color.get(channel).ok_or(Raised::Index)?;
            if usize::from(*value) != i {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// A block of data with its length in front; `None` at the end of them.
fn block<'a>(file: &mut File<'a>) -> Option<&'a [u8]> {
    match file.byte() {
        None | Some(0) => None,
        Some(length) => Some(file.read(length.into())),
    }
}

fn skip_blocks(file: &mut File) {
    while block(file).is_some_and(|b| !b.is_empty()) {}
}

pub(super) struct Gif<'a> {
    file: File<'a>,
    size: (u32, u32),
    /// Left, top, right and bottom of the picture.
    frame: [u32; 4],
    /// `None`: gray values
    palette: Option<&'a [u8]>,
    /// A gray palette of the picture hides the colors of the file from
    /// Pillow's mode, but not from its pixels.
    mislabeled: bool,
    transparent: Option<u8>,
    code_bits: u8,
    interlaced: bool,
    start: usize,
    raster: Option<Raster>,
    info: Info,
}

impl<'a> Gif<'a> {
    pub(super) fn open(data: &'a [u8]) -> Result<Self, Raised> {
        let mut file = File::new(data);
        let screen = file.read(13);
        let mut size = (u32::from(u16le(screen, 6)?), u32::from(u16le(screen, 8)?));
        let flags = *screen.get(10).ok_or(Raised::Index)?;
        let mut global = None;
        if flags & 128 != 0 {
            screen.get(11).ok_or(Raised::Index)?;
            let colors = file.read(6 << (flags & 7));
            if has_colors(colors)? {
                global = Some(colors);
            }
        }
        let (mut transparent, mut disposal) = (None, 0);
        let picture = loop {
            let Some(kind) = file.byte().filter(|&b| b != b';') else {
                return Err(Raised::Eof("no picture".into()));
            };
            match kind {
                b'!' => {
                    let label = file.byte();
                    let mut content = block(&mut file);
                    match (label.ok_or(Raised::Index)?, content) {
                        (249, Some(control)) => {
                            let flags = *control.first().ok_or(Raised::Index)?;
                            if flags & 1 != 0 {
                                transparent = Some(*control.get(3).ok_or(Raised::Index)?);
                            }
                            u16le(control, 1)?;
                            if flags >> 2 & 7 != 0 {
                                disposal = flags >> 2 & 7;
                            }
                        }
                        (254, _) => {
                            while content.is_some_and(|b| !b.is_empty()) {
                                content = block(&mut file);
                            }
                            continue;
                        }
                        (255, Some(name)) if name.starts_with(b"NETSCAPE2.0") => {
                            block(&mut file);
                        }
                        _ => {}
                    }
                    skip_blocks(&mut file);
                }
                b',' => break file.read(9),
                _ => {}
            }
        };
        let place = [0, 2, 4, 6].map(|at| u16le(picture, at).map(u32::from));
        let [left, top, width, height] = place;
        let (left, top) = (left?, top?);
        let (right, bottom) = (left + width?, top + height?);
        if right > size.0 || bottom > size.1 {
            size = (size.0.max(right), size.1.max(bottom));
            check_pixels(size)?;
        }
        let flags = *picture.get(8).ok_or(Raised::Index)?;
        let (mut palette, mut mislabeled) = (global, false);
        if flags & 128 != 0 {
            let colors = file.read(6 << (flags & 7));
            if has_colors(colors)? {
                palette = Some(colors);
            } else {
                mislabeled = global.is_some();
            }
        }
        let code_bits = file.byte().ok_or(Raised::Index)?;
        if disposal == 2 || (disposal > 2 && transparent.is_some()) {
            check_pixels((right - left, bottom - top))?;
        }
        if size.0 == 0 || size.1 == 0 {
            return Err(Raised::syntax("not identified by this driver"));
        }
        let info = Info {
            transparency: transparent.map(|index| Transparency::Value(index.into())),
            ..Info::default()
        };
        Ok(Self {
            start: file.pos,
            file,
            size,
            frame: [left, top, right, bottom],
            palette,
            mislabeled,
            transparent,
            code_bits,
            interlaced: flags & 64 != 0,
            raster: None,
            info,
        })
    }
}

impl Reader for Gif<'_> {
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
        let mode = match self.palette {
            Some(_) => Mode::Palette,
            None => Mode::Gray,
        };
        let mut raster = Raster::new(mode, width, height);
        if let Some(palette) = self.palette {
            raster.colors = Some(Box::new(Colors::new(palette, 3, [0, 1, 2])?));
        }
        if let Some(index) = self.transparent {
            raster.data.fill(index);
        }
        let area = match self.frame {
            [0, _, 0, _] => [0, 0, width, height],
            [left, top, right, bottom] if left < right && top < bottom => {
                [left, top, right - left, bottom - top].map(|v| v as usize)
            }
            _ => return Err(Raised::value("tile cannot extend outside image")),
        };
        let mut decoder = Decoder::new(self.code_bits.into(), self.interlaced, area);
        self.file.pos = self.start;
        // What the decoder has not used stays in front of the next part.
        let mut from = self.start;
        let failed = loop {
            if self.file.read(BLOCK).is_empty() {
                return Err(truncated(self.file.pos.max(from) - from));
            }
            match decoder.decode(&self.file.data[from..self.file.pos], &mut raster) {
                Step::More(used) => from += used,
                Step::Finished => break false,
                Step::Failed => break true,
            }
        };
        self.raster = Some(raster);
        if failed {
            if self.mislabeled && self.transparent.is_some() {
                self.info.transparency = Some(Transparency::Impossible);
            }
            return Err(Raised::os("broken data stream when reading image file"));
        }
        Ok(())
    }

    fn into_parts(self: Box<Self>) -> (Raster, Info) {
        let raster = self
            .raster
            .unwrap_or_else(|| Raster::new(Mode::Gray, self.size.0 as usize, self.size.1 as usize));
        (raster, self.info)
    }
}

enum Step {
    /// More data is needed; so many bytes are used up.
    More(usize),
    Finished,
    /// `err_code < 0`
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Start,
    /// The table is empty.
    Clear,
    First,
    Next,
}

/// `ImagingGifDecode`
struct Decoder {
    bits: u32,
    clear: usize,
    end: usize,
    area: [usize; 4],
    /// The pass of an interlaced picture; 0: the last one.
    pass: u8,
    step: usize,
    x: usize,
    y: usize,
    state: State,
    next: usize,
    code_size: u32,
    hold: u32,
    held: u32,
    /// What is left of the current block.
    block: usize,
    last_code: usize,
    last: u8,
    data: Vec<u8>,
    link: Vec<u16>,
    /// A string, built from its end.
    string: Vec<u8>,
}

impl Decoder {
    fn new(bits: u32, interlaced: bool, area: [usize; 4]) -> Self {
        Self {
            bits,
            clear: 1usize.checked_shl(bits).unwrap_or(0),
            end: 0,
            area,
            pass: u8::from(interlaced),
            step: if interlaced { 8 } else { 1 },
            x: 0,
            y: 0,
            state: State::Start,
            next: 0,
            code_size: 0,
            hold: 0,
            held: 0,
            block: 0,
            last_code: 0,
            last: 0,
            data: vec![0; TABLE],
            link: vec![0; TABLE],
            string: Vec::with_capacity(TABLE),
        }
    }

    fn decode(&mut self, data: &[u8], image: &mut Raster) -> Step {
        let mut at = 0;
        if self.state == State::Start {
            if self.bits > TABLE_BITS {
                return Step::Failed;
            }
            self.end = self.clear + 1;
            self.state = State::Clear;
        }
        loop {
            if self.state == State::Clear {
                self.next = self.clear + 2;
                self.code_size = self.bits + 1;
                self.state = State::First;
            }
            while self.held < self.code_size {
                let Some(&byte) = data.get(at) else {
                    return Step::More(at);
                };
                if self.block > 0 {
                    self.block -= 1;
                    self.hold |= u32::from(byte) << self.held;
                    self.held += 8;
                } else {
                    // Only a whole block is taken.
                    if data.len() - at < usize::from(byte) + 1 {
                        return Step::More(at);
                    }
                    self.block = byte.into();
                }
                at += 1;
            }
            let code = (self.hold & ((1 << self.code_size) - 1)) as usize;
            self.hold >>= self.code_size;
            self.held -= self.code_size;
            if code == self.clear {
                if self.state != State::First {
                    self.state = State::Clear;
                }
                continue;
            }
            if code == self.end {
                // More pixels may follow with the next part of the file.
                return Step::More(at);
            }
            self.string.clear();
            if self.state == State::First {
                if code > self.clear {
                    return Step::Failed;
                }
                self.last_code = code;
                self.last = code as u8;
                self.state = State::Next;
                self.string.push(self.last);
            } else if !self.expand(code) {
                return Step::Failed;
            }
            if self.put(image) {
                return Step::Finished;
            }
        }
    }

    /// Looks up a code and adds the next one.
    fn expand(&mut self, code: usize) -> bool {
        if code > self.next {
            return false;
        }
        let mut c = code;
        if c == self.next {
            self.string.push(self.last);
            c = self.last_code;
        }
        while c >= self.clear {
            if self.string.len() >= TABLE || c >= TABLE {
                return false;
            }
            self.string.push(self.data[c]);
            c = self.link[c].into();
        }
        self.last = c as u8;
        self.string.push(self.last);
        if self.next < TABLE {
            self.data[self.next] = self.last;
            self.link[self.next] = self.last_code as u16;
            if self.next == (1 << self.code_size) - 1 && self.code_size < TABLE_BITS {
                self.code_size += 1;
            }
            self.next += 1;
        }
        self.last_code = code;
        true
    }

    /// Writes the string; `true` after the last pixel.
    fn put(&mut self, image: &mut Raster) -> bool {
        let [left, top, width, height] = self.area;
        for &value in self.string.iter().rev() {
            image.data[(self.y + top) * image.width + left + self.x] = value;
            self.x += 1;
            if self.x < width {
                continue;
            }
            self.x = 0;
            self.y += self.step;
            while self.y >= height {
                (self.step, self.y, self.pass) = match self.pass {
                    1 => (8, 4, 2),
                    2 => (4, 2, 3),
                    3 => (2, 1, 0),
                    _ => return true,
                };
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gray_palettes_have_no_colors() {
        assert_eq!(has_colors(&[0, 0, 0, 1, 1, 1]), Ok(false));
        assert_eq!(has_colors(&[0, 0, 0, 1, 1, 2]), Ok(true));
        assert_eq!(has_colors(&[0, 0, 0, 1]), Err(Raised::Index));
        assert_eq!(has_colors(&[0, 0, 0, 2]), Ok(true));
        assert_eq!(has_colors(&[]), Ok(false));
    }

    #[test]
    fn rows_of_an_interlaced_picture() {
        let mut image = Raster::new(Mode::Gray, 1, 9);
        let mut decoder = Decoder::new(2, true, [0, 0, 1, 9]);
        decoder.string = (1..=9).rev().collect();
        assert!(decoder.put(&mut image));
        assert_eq!(image.data, [1, 6, 4, 7, 3, 8, 5, 9, 2]);
    }
}

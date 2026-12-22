// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The chunks of a WebP file. Follows `demux.c` and `webp_dec.c` of libwebp
//! 1.6.0 (BSD 3-clause license, Copyright 2010 Google Inc.). `None` stands
//! for every kind of error: the reference tells none of them apart.

use super::{lossless, lossy, u24};

const HEADER: usize = 8;
const LARGEST: u32 = u32::MAX - 9;
/// Pictures have fewer pixels than this.
const AREA: u64 = 1 << 32;

mod flag {
    pub(super) const ANIMATION: u8 = 0x02;
    pub(super) const XMP: u8 = 0x04;
    pub(super) const EXIF: u8 = 0x08;
    pub(super) const ALPHA: u8 = 0x10;
    pub(super) const VALID: u8 = 0x3e;
}

/// The first picture and where it is on the canvas.
#[derive(Clone, Copy, Debug)]
pub(super) struct Picture<'a> {
    pub(super) left: u32,
    pub(super) top: u32,
    pub(super) lossless: bool,
    /// With the byte that fills an odd chunk.
    pub(super) data: &'a [u8],
    /// The content of an `ALPH` chunk.
    pub(super) alpha: Option<&'a [u8]>,
}

#[derive(Debug)]
pub(super) struct Container<'a> {
    pub(super) size: (u32, u32),
    /// `WebPGetFeatures`: whether Pillow makes an image with alpha.
    pub(super) has_alpha: bool,
    pub(super) picture: Picture<'a>,
    pub(super) exif: Option<&'a [u8]>,
    pub(super) xmp: Option<&'a [u8]>,
}

impl<'a> Container<'a> {
    /// `WebPDemux`
    pub(super) fn read(file: &'a [u8]) -> Option<Self> {
        let size = u32::from_le_bytes(file.get(4..8)?.try_into().ok()?);
        if !(HEADER as u32..=LARGEST).contains(&size) || file.len() < 20 {
            return None;
        }
        let end = usize::try_from(size).ok()?.checked_add(HEADER)?;
        let mut chunks = Chunks {
            data: file.get(..end)?,
            at: 12,
        };
        if chunks.data.get(12..16)? == b"VP8X" {
            return chunks.extended();
        }
        let found = chunks.picture(0)?;
        let image = found.image?;
        Some(Self {
            size: image.size,
            has_alpha: image.has_alpha,
            picture: image.picture(None, (0, 0)),
            exif: None,
            xmp: None,
        })
    }
}

/// A chunk of the file: its kind, its content, and that with the byte that
/// fills it up to an even length.
struct Chunk<'a> {
    kind: [u8; 4],
    content: &'a [u8],
    filled: &'a [u8],
}

#[derive(Clone, Copy)]
struct Image<'a> {
    lossless: bool,
    data: &'a [u8],
    size: (u32, u32),
    has_alpha: bool,
}

impl<'a> Image<'a> {
    fn picture(self, alpha: Option<&'a [u8]>, (left, top): (u32, u32)) -> Picture<'a> {
        Picture {
            left,
            top,
            lossless: self.lossless,
            data: self.data,
            alpha,
        }
    }
}

/// What belongs to one picture.
#[derive(Default)]
struct Found<'a> {
    image: Option<Image<'a>>,
    alpha: Option<&'a [u8]>,
    /// The alpha comes after the image.
    misplaced: bool,
}

struct Chunks<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Chunks<'a> {
    fn left(&self) -> usize {
        self.data.len() - self.at
    }

    fn next(&mut self) -> Option<Chunk<'a>> {
        let head = self.data.get(self.at..self.at + HEADER)?;
        let size = u32::from_le_bytes(head[4..].try_into().ok()?);
        if size > LARGEST {
            return None;
        }
        let size = usize::try_from(size).ok()?;
        let start = self.at + HEADER;
        let filled = self.data[start..].get(..size.checked_add(size & 1)?)?;
        self.at = start + filled.len();
        Some(Chunk {
            kind: head[..4].try_into().ok()?,
            content: &filled[..size],
            filled,
        })
    }

    /// Whether another chunk follows; it must have a whole header.
    fn goes_on(&self) -> Option<bool> {
        match self.left() {
            0 => Some(false),
            1..HEADER => None,
            _ => Some(true),
        }
    }

    /// `StoreFrame`
    fn picture(&mut self, minimum: usize) -> Option<Found<'a>> {
        if self.left() < HEADER.max(minimum) {
            return None;
        }
        let mut found = Found::default();
        loop {
            let start = self.at;
            let chunk = self.next()?;
            match &chunk.kind {
                b"ALPH" if found.alpha.is_none() => {
                    found.alpha = Some(chunk.content);
                    found.misplaced = found.image.is_some();
                }
                // It has an alpha of its own.
                b"VP8L" if found.alpha.is_some() => return None,
                b"VP8L" if found.image.is_none() => {
                    let (size, has_alpha) = lossless::features(chunk.filled)?;
                    found.image = Some(Image {
                        lossless: true,
                        data: chunk.filled,
                        size,
                        has_alpha,
                    });
                }
                b"VP8 " if found.image.is_none() => {
                    let size = lossy::features(chunk.filled, chunk.content.len())?;
                    found.image = Some(Image {
                        lossless: false,
                        data: chunk.filled,
                        size,
                        has_alpha: false,
                    });
                }
                _ => {
                    self.at = start;
                    return Some(found);
                }
            }
            if !self.goes_on()? {
                return Some(found);
            }
        }
    }

    /// `ParseVP8X` and `IsValidExtendedFormat`
    fn extended(mut self) -> Option<Container<'a>> {
        let head = self.next()?;
        if head.content.len() < 10 {
            return None;
        }
        let flags = head.content[0];
        let size = (u24(head.content, 4) + 1, u24(head.content, 7) + 1);
        if u64::from(size.0) * u64::from(size.1) >= AREA || flags & !flag::VALID != 0 {
            return None;
        }
        let animated = flags & flag::ANIMATION != 0;
        let (mut exif, mut xmp) = (None, None);
        let (mut picture, mut has_alpha) = (None, flags & flag::ALPHA != 0);
        let mut announced = false;
        while self.goes_on()? {
            let start = self.at;
            let chunk = self.next()?;
            match &chunk.kind {
                b"VP8X" => return None,
                b"ALPH" | b"VP8 " | b"VP8L" => {
                    if announced || animated || picture.is_some() {
                        return None;
                    }
                    self.at = start;
                    let mut found = self.picture(0)?;
                    let image = found.image?;
                    if image.size != size {
                        return None;
                    }
                    // `WebPGetFeatures` has its own opinion.
                    if image.lossless {
                        has_alpha = image.has_alpha;
                    }
                    has_alpha |= found.alpha.is_some() && !found.misplaced;
                    if flags & flag::ALPHA == 0 {
                        found.alpha = None;
                    } else if found.misplaced {
                        return None;
                    }
                    picture = Some(image.picture(found.alpha, (0, 0)));
                }
                b"ANIM" => {
                    if chunk.filled.len() < 6 {
                        return None;
                    }
                    announced = true;
                }
                b"ANMF" => {
                    if !announced {
                        return None;
                    }
                    let end = self.at;
                    self.at = start + HEADER;
                    let frame = self.frame(end)?;
                    if let (true, Some((found, place))) = (animated, frame) {
                        let image = found.image?;
                        let fits = |offset: u32, side: u32, whole: u32| offset + side <= whole;
                        if found.misplaced
                            || !fits(place.0, image.size.0, size.0)
                            || !fits(place.1, image.size.1, size.1)
                        {
                            return None;
                        }
                        picture = picture.or(Some(image.picture(found.alpha, place)));
                    }
                }
                b"EXIF" if flags & flag::EXIF != 0 => exif = exif.or(Some(chunk.content)),
                b"XMP " if flags & flag::XMP != 0 => xmp = xmp.or(Some(chunk.content)),
                _ => {}
            }
        }
        Some(Container {
            size,
            has_alpha: has_alpha || head.content.len() != 10,
            picture: picture?,
            exif,
            xmp,
        })
    }

    /// `ParseAnimationFrame`: a picture and its place, or nothing if the
    /// chunk has something else.
    #[allow(clippy::type_complexity)]
    fn frame(&mut self, end: usize) -> Option<Option<(Found<'a>, (u32, u32))>> {
        let head = self.data[self.at..end].get(..16)?;
        let place = (2 * u24(head, 0), 2 * u24(head, 3));
        let [width, height] = [6, 9].map(|at| u64::from(u24(head, at)) + 1);
        if width * height >= AREA {
            return None;
        }
        self.at += head.len();
        let found = self.picture(end - self.at)?;
        if self.at > end {
            return None;
        }
        let some = found.image.is_some() || found.alpha.is_some();
        Some(some.then_some((found, place)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(kind: &[u8; 4], content: &[u8]) -> Vec<u8> {
        let mut out = kind.to_vec();
        out.extend((content.len() as u32).to_le_bytes());
        out.extend(content);
        out.resize(out.len().next_multiple_of(2), 0);
        out
    }

    fn file(chunks: &[Vec<u8>]) -> Vec<u8> {
        let content = [b"WEBP".to_vec(), chunks.concat()].concat();
        chunk(b"RIFF", &content)
    }

    fn head(flags: u8, width: u8, height: u8) -> Vec<u8> {
        chunk(
            b"VP8X",
            &[flags, 0, 0, 0, width - 1, 0, 0, height - 1, 0, 0],
        )
    }

    /// Only the header of a picture of 3x2.
    fn image() -> Vec<u8> {
        chunk(b"VP8L", &[0x2f, 2, 0x40, 0, 0x10, 0, 0])
    }

    #[test]
    fn simple_files() {
        let data = file(&[image()]);
        let container = Container::read(&data).unwrap();
        assert_eq!(container.size, (3, 2));
        assert!(container.has_alpha && container.picture.lossless);
        assert_eq!(container.picture.data.len(), 8);
        // What follows is not looked at, but it has to be a chunk.
        assert!(Container::read(&file(&[image(), chunk(b"ABCD", b"123")])).is_some());
        assert!(Container::read(&file(&[image(), vec![0; 6]])).is_none());
        assert!(Container::read(&data[..data.len() - 1]).is_none());
    }

    #[test]
    fn extended_files() {
        let exif = chunk(b"EXIF", b"abc");
        let data = file(&[head(flag::EXIF, 3, 2), image(), exif.clone(), exif]);
        let container = Container::read(&data).unwrap();
        assert_eq!(container.exif, Some(&b"abc"[..]));
        assert_eq!(container.xmp, None);
        assert!(Container::read(&file(&[head(0, 4, 2), image()])).is_none());
        assert!(Container::read(&file(&[head(0, 3, 2)])).is_none());
        assert!(Container::read(&file(&[head(0x40, 3, 2), image()])).is_none());
        assert!(Container::read(&file(&[head(0, 3, 2), image(), image()])).is_none());
    }

    #[test]
    fn animations() {
        let start = chunk(b"ANIM", &[0; 6]);
        let frame = |x: u8| {
            let place = [x, 0, 0, 0, 0, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0];
            chunk(b"ANMF", &[place.to_vec(), image()].concat())
        };
        let data = file(&[head(2, 7, 2), start.clone(), frame(2), frame(0)]);
        let container = Container::read(&data).unwrap();
        assert_eq!(container.picture.left, 4);
        assert!(!container.has_alpha);
        // Outside of the canvas, also for a picture nobody asks for.
        let data = file(&[head(2, 7, 2), start.clone(), frame(2), frame(3)]);
        assert!(Container::read(&data).is_none());
        assert!(Container::read(&file(&[head(2, 7, 2), frame(2)])).is_none());
        assert!(Container::read(&file(&[head(2, 7, 2), start.clone()])).is_none());
        // Without the flag of an animation there is no picture in here.
        assert!(Container::read(&file(&[head(0, 7, 2), start, frame(2)])).is_none());
    }
}

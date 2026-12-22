// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! WebP, the first picture of the file. Follows `PIL/WebPImagePlugin.py` and
//! `_webp.c` of Pillow 13.0.0 (MIT-CMU license, Jeffrey A. Clark and
//! contributors), and libwebp 1.6.0 (BSD 3-clause license, Copyright 2010
//! Google Inc.): its demuxer, its animation decoder and what these need.
//!
//! libwebp gives a whole picture or none, so a damaged file has no pixels
//! here either.

mod alpha;
mod chunks;
mod loops;
mod lossless;
mod lossy;
mod predict;
mod tables;

use chunks::Container;

use super::exif::Xmp;
use super::file::Raised;
use super::raster::{Mode, Raster};
use super::{check_pixels, Info, Reader};

/// `_accept`
pub(super) fn accepts(data: &[u8]) -> bool {
    data.starts_with(b"RIFF")
        && data.get(8..12) == Some(b"WEBP")
        && matches!(data.get(12..16), Some(b"VP8 " | b"VP8X" | b"VP8L"))
}

/// Width and height as 14 bits each; the two bits above are for scaling.
fn small_size(data: &[u8]) -> (u32, u32) {
    let side = |at: usize| u32::from(u16::from_le_bytes([data[at], data[at + 1]]) & 0x3fff);
    (side(0), side(2))
}

fn u24(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], 0])
}

/// `_get_size`
fn announced(data: &[u8]) -> Option<(u32, u32)> {
    match data.get(12..16)? {
        b"VP8 " if data.len() >= 30 && data[23..26] == lossy::START => {
            Some(small_size(&data[26..]))
        }
        b"VP8X" if data.len() >= 30 => Some((u24(data, 24) + 1, u24(data, 27) + 1)),
        b"VP8L" if data.len() >= 25 && data[20] == lossless::MAGIC => {
            let bits = u32::from_le_bytes(data[21..25].try_into().ok()?);
            Some(((bits & 0x3fff) + 1, (bits >> 14 & 0x3fff) + 1))
        }
        _ => None,
    }
}

pub(super) struct WebP<'a> {
    container: Container<'a>,
    raster: Option<Raster>,
    broken: bool,
    info: Info,
}

impl<'a> WebP<'a> {
    pub(super) fn open(data: &'a [u8]) -> Result<Self, Raised> {
        if let Some(size) = announced(data) {
            check_pixels(size)?;
        }
        let container =
            Container::read(data).ok_or_else(|| Raised::os("could not create decoder object"))?;
        let full = |chunk: Option<&'a [u8]>| chunk.filter(|c| !c.is_empty()).map(<[u8]>::to_vec);
        let mut info = Info::default();
        info.notes.exif = full(container.exif);
        info.notes.xmp = full(container.xmp).map(Xmp::Bytes);
        Ok(Self {
            container,
            raster: None,
            broken: false,
            info,
        })
    }
}

impl Reader for WebP<'_> {
    fn size(&self) -> (u32, u32) {
        self.container.size
    }

    fn load(&mut self) -> Result<(), Raised> {
        if self.raster.is_some() {
            return Ok(());
        }
        if !self.broken {
            self.raster = draw(&self.container);
            self.broken = self.raster.is_none();
        }
        if self.broken {
            return Err(Raised::os("failed to read next frame"));
        }
        Ok(())
    }

    fn into_parts(self: Box<Self>) -> (Raster, Info) {
        let (width, height) = self.container.size;
        let mode = mode(&self.container);
        let raster = self
            .raster
            .unwrap_or_else(|| Raster::new(mode, width as usize, height as usize));
        (raster, self.info)
    }

    fn info(&self) -> &Info {
        &self.info
    }
}

fn mode(container: &Container) -> Mode {
    if container.has_alpha {
        Mode::Rgba
    } else {
        Mode::Rgb
    }
}

/// `WebPAnimDecoderGetNext` for the first picture: it goes onto an empty
/// canvas, black and transparent.
fn draw(container: &Container) -> Option<Raster> {
    let (width, height) = container.size;
    let picture = &container.picture;
    let mode = mode(container);
    let mut raster = Raster::new(mode, width as usize, height as usize);
    let (left, top) = (picture.left as usize, picture.top as usize);
    let bytes = mode.bytes();
    let put = |y: usize, pixels: &[[u8; 4]]| {
        let row = &mut raster.row(top + y)[left * bytes..];
        for (to, from) in row.chunks_exact_mut(bytes).zip(pixels) {
            to.copy_from_slice(&from[..bytes]);
        }
    };
    if picture.lossless {
        lossless::draw(picture.data, put)?;
    } else {
        lossy::draw(picture.data, picture.alpha, put)?;
    }
    Some(raster)
}

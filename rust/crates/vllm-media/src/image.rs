// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! One image of a request, from the bytes of the file to RGB pixels. Follows
//! `vllm/multimodal/media/image.py`, `vllm/multimodal/image.py` and Pillow's
//! `Image.open` (Pillow 13.0.0, MIT-CMU license, Jeffrey A. Clark and
//! contributors).
//!
//! The reference opens a file, loads it inside of `exif_transpose` and
//! ignores every error in there, then loads it again. Pillow counts an image
//! as loaded before it reports that the data is broken, so the second try
//! often succeeds: with the part of the picture that was decoded, and without
//! the turn the EXIF orientation asks for. [`decode`] does the same.

mod bmp;
mod exif;
mod file;
mod gif;
mod inflate;
mod jpeg;
mod png;
mod raster;
mod webp;

use exif::Notes;
use file::Raised;
use raster::{Raster, Transparency};

/// Pillow's `2 * MAX_IMAGE_PIXELS`: more pixels are a decompression bomb.
const MAX_PIXELS: u64 = 178_956_970;

/// `ImageFile.MAXBLOCK`: what a decoder gets at once.
const BLOCK: usize = 65536;

/// 8 bits for red, green and blue, row by row.
#[derive(Clone, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Image({}x{})", self.width, self.height)
    }
}

/// Why an image cannot be used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageError {
    pub message: String,
    /// The reference fails here with something else than a `ValueError`,
    /// which it does not take for a mistake of the client.
    pub unexpected: bool,
}

impl std::fmt::Display for ImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ImageError {}

impl From<Raised> for ImageError {
    fn from(raised: Raised) -> Self {
        let (message, unexpected) = match raised {
            Raised::Syntax(text) | Raised::Os(text) => {
                (format!("Failed to load image: {text}"), false)
            }
            Raised::Value(text) => (text, false),
            Raised::Type(text) | Raised::Eof(text) => (text, true),
            Raised::Index | Raised::Struct => ("the image ends too early".into(), true),
        };
        Self {
            message,
            unexpected,
        }
    }
}

/// `info`, as far as it changes the pixels
#[derive(Clone, Debug, Default)]
struct Info {
    notes: Notes,
    transparency: Option<Transparency>,
}

/// `ImageFile`: a file whose header has been read.
trait Reader {
    fn size(&self) -> (u32, u32);

    /// `load`. After an error it may be called again and then goes on like
    /// Pillow, which may be a success.
    fn load(&mut self) -> Result<(), Raised>;

    fn into_parts(self: Box<Self>) -> (Raster, Info);

    fn info(&self) -> &Info;
}

/// What `ImageMediaIO.load_bytes` makes of a file.
pub fn decode(data: &[u8]) -> Result<Image, ImageError> {
    let mut reader = open(data)?;
    // `exif_transpose`, whose errors are ignored
    let turn = match reader.load() {
        Ok(()) => reader.info().notes.turn(),
        Err(_) => {
            reader.load()?;
            None
        }
    };
    let (mut raster, info) = reader.into_parts();
    if let Some(turn) = turn {
        raster = raster.transpose(turn);
    }
    let (width, height) = (raster.width, raster.height);
    let rgb = raster.into_rgb(info.transparency.as_ref())?;
    Ok(Image { width, height, rgb })
}

/// `Image.open`
fn open(data: &[u8]) -> Result<Box<dyn Reader + '_>, ImageError> {
    let opened: Result<Box<dyn Reader>, Raised> = if data.starts_with(b"BM") {
        bmp::Bmp::open(data).map(|reader| Box::new(reader) as _)
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        gif::Gif::open(data).map(|reader| Box::new(reader) as _)
    } else if data.starts_with(jpeg::MAGIC) {
        jpeg::Jpeg::open(data).map(|reader| Box::new(reader) as _)
    } else if data.starts_with(png::MAGIC) {
        png::Png::open(data).map(|reader| Box::new(reader) as _)
    } else if webp::accepts(data) {
        webp::WebP::open(data).map(|reader| Box::new(reader) as _)
    } else {
        Err(Raised::syntax("no format of ours"))
    };
    match opened {
        Ok(reader) => {
            check_pixels(reader.size())?;
            Ok(reader)
        }
        Err(raised) if raised.declines() => Err(Raised::os("cannot identify image file").into()),
        Err(raised) => Err(raised.into()),
    }
}

/// `_decompression_bomb_check`
fn check_pixels((width, height): (u32, u32)) -> Result<(), Raised> {
    let pixels = u64::from(width.max(1)) * u64::from(height.max(1));
    if pixels > MAX_PIXELS {
        return Err(Raised::os(format!(
            "Image size ({pixels} pixels) exceeds limit of {MAX_PIXELS} pixels, \
             could be decompression bomb DOS attack."
        )));
    }
    Ok(())
}

/// `ImageFile.load` at the end of the file, with what the decoder could not
/// use yet.
fn truncated(left: usize) -> Raised {
    Raised::os(format!(
        "image file is truncated ({left} bytes not processed)"
    ))
}

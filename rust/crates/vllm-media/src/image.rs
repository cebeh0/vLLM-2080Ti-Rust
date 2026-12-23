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
pub(crate) use inflate::{crc32, Inflate, Status};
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

/// What `ImageMediaIO.load_bytes` makes of a file without limits.
pub fn decode(data: &[u8]) -> Result<Image, ImageError> {
    decode_within(data, |_, _| Ok(()))
}

/// The same with a look at the width and the height before the pixels are
/// read. The text of an error of `check` becomes that of the image.
pub(crate) fn decode_within(
    data: &[u8],
    check: impl FnOnce(u32, u32) -> Result<(), String>,
) -> Result<Image, ImageError> {
    let mut reader = open(data)?;
    let (width, height) = reader.size();
    check(width, height).map_err(Raised::Value)?;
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
    } else if let Some(format) = other_format(data) {
        Err(Raised::Value(format!(
            "Unsupported image format {format}. This server reads PNG, JPEG, WebP, GIF and BMP."
        )))
    } else {
        Err(Raised::syntax("no format of ours"))
    };
    match opened {
        Ok(reader) => {
            check_pixels(reader.size())?;
            Ok(reader)
        }
        // The text of Pillow, as the reference cleans it.
        Err(raised) if raised.declines() => {
            Err(Raised::os("cannot identify image file <_io.BytesIO object>").into())
        }
        Err(raised) => Err(raised.into()),
    }
}

/// Formats that Pillow reads and this server does not, as far as their start
/// tells them.
fn other_format(data: &[u8]) -> Option<&'static str> {
    const STARTS: [(&[u8], &str); 14] = [
        (b"II*\0", "TIFF"),
        (b"MM\0*", "TIFF"),
        (b"II+\0", "TIFF"),
        (b"MM\0+", "TIFF"),
        (b"\xff\x4f\xff\x51", "JPEG 2000"),
        (b"\0\0\0\x0cjP  \r\n\x87\n", "JPEG 2000"),
        (b"\0\0\x01\0", "ICO"),
        (b"\0\0\x02\0", "CUR"),
        (b"8BPS", "PSD"),
        (b"DDS ", "DDS"),
        (b"icns", "ICNS"),
        (b"qoif", "QOI"),
        (b"%!PS", "EPS"),
        (b"\x59\xa6\x6a\x95", "Sun raster"),
    ];
    if let Some((_, name)) = STARTS.iter().find(|(start, _)| data.starts_with(start)) {
        return Some(name);
    }
    if data.get(4..8) == Some(b"ftyp") {
        return matches!(data.get(8..12)?, b"avif" | b"avis" | b"mif1" | b"msf1").then_some("AVIF");
    }
    let is_pnm = matches!(data, [b'P', b'1'..=b'7', space, ..] if space.is_ascii_whitespace());
    is_pnm.then_some("PNM")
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_format_that_is_not_read_is_named() {
        let named = |start: &[u8]| {
            let error = decode(&[start, &[0; 20]].concat()).unwrap_err();
            assert!(!error.unexpected);
            let format = error.message.strip_prefix("Unsupported image format ");
            let format = format.and_then(|text| text.split_once(". This server reads "));
            format.map(|(name, _)| name.to_owned())
        };
        let name = |start: &[u8]| named(start).unwrap_or_default();
        assert_eq!(name(b"II*\0"), "TIFF");
        assert_eq!(name(b"8BPS"), "PSD");
        assert_eq!(name(b"\0\0\0\x18ftypavif"), "AVIF");
        assert_eq!(name(b"P6 1 1 255 "), "PNM");
        assert_eq!(named(b"\0\0\0\x18ftypisom"), None);
        assert_eq!(named(b"P8 "), None);
        assert_eq!(named(b"hello"), None);
    }
}

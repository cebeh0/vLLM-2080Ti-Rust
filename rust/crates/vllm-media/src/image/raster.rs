// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Pixels as Pillow holds them, and the few of its conversions a request
//! needs. Follows `Convert.c`, `Paste.c`, `Geometry.c` and `Palette.c` of
//! Pillow 13.0.0 (MIT-CMU license, Jeffrey A. Clark and contributors).

use super::file::Raised;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// One bit, held as 0 or 255.
    Bit,
    Gray,
    GrayAlpha,
    Palette,
    Rgb,
    Rgba,
    Cmyk,
    /// 16-bit gray, low byte first.
    Gray16,
}

impl Mode {
    pub(crate) fn bytes(self) -> usize {
        match self {
            Self::Bit | Self::Gray | Self::Palette => 1,
            Self::GrayAlpha | Self::Gray16 => 2,
            Self::Rgb => 3,
            Self::Rgba | Self::Cmyk => 4,
        }
    }
}

/// `info["transparency"]`
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Transparency {
    /// A gray value or a palette index.
    Value(u32),
    Color([u32; 3]),
    /// One alpha value for each entry of the palette.
    Alphas(Vec<u8>),
    /// A text chunk of this name, with so many characters.
    Text(usize),
    /// Pillow has no conversion for the image it made.
    Impossible,
}

/// The colors of [`Mode::Palette`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Colors([[u8; 4]; 256]);

impl Colors {
    /// `putpalette` with a palette of `size` bytes per color, in the order
    /// that `rgb` gives.
    pub(crate) fn new(data: &[u8], size: usize, rgb: [usize; 3]) -> Result<Self, Raised> {
        if data.len() / size > 256 {
            return Err(Raised::value("invalid palette size"));
        }
        let mut colors = [[0, 0, 0, 255]; 256];
        for (color, part) in colors.iter_mut().zip(data.chunks_exact(size)) {
            for (to, from) in rgb.into_iter().enumerate() {
                color[to] = part[from];
            }
        }
        Ok(Self(colors))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Raster {
    pub(crate) mode: Mode,
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// Row by row without gaps.
    pub(crate) data: Vec<u8>,
    pub(crate) colors: Option<Box<Colors>>,
}

/// `Image.Transpose`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Turn {
    FlipLeftRight,
    Rotate180,
    FlipTopBottom,
    Transpose,
    Rotate270,
    Transverse,
    Rotate90,
}

impl Turn {
    /// The way an EXIF orientation is undone.
    pub(crate) fn of(orientation: i64) -> Option<Self> {
        Some(match orientation {
            2 => Self::FlipLeftRight,
            3 => Self::Rotate180,
            4 => Self::FlipTopBottom,
            5 => Self::Transpose,
            6 => Self::Rotate270,
            7 => Self::Transverse,
            8 => Self::Rotate90,
            _ => return None,
        })
    }
}

/// `a * b / 255`, rounded.
fn scale(a: u8, b: u8) -> u32 {
    let t = u32::from(a) * u32::from(b) + 128;
    ((t >> 8) + t) >> 8
}

/// `in1` where the mask is 0 and `in2` where it is 255.
fn blend(mask: u8, in1: u8, in2: u8) -> u8 {
    let mask = u32::from(mask);
    let t = u32::from(in1) * (255 - mask) + u32::from(in2) * mask + 128;
    (((t >> 8) + t) >> 8) as u8
}

impl Raster {
    /// Zeros in every channel, as `Image.core.new` makes it.
    pub(crate) fn new(mode: Mode, width: usize, height: usize) -> Self {
        Self {
            mode,
            width,
            height,
            data: vec![0; mode.bytes() * width * height],
            colors: None,
        }
    }

    pub(crate) fn row(&mut self, y: usize) -> &mut [u8] {
        let stride = self.mode.bytes() * self.width;
        &mut self.data[y * stride..(y + 1) * stride]
    }

    pub(crate) fn transpose(&self, turn: Turn) -> Self {
        let (w, h, size) = (self.width, self.height, self.mode.bytes());
        let swaps = !matches!(
            turn,
            Turn::FlipLeftRight | Turn::Rotate180 | Turn::FlipTopBottom
        );
        let (width, height) = if swaps { (h, w) } else { (w, h) };
        let mut data = Vec::with_capacity(self.data.len());
        for y in 0..height {
            for x in 0..width {
                let (from_x, from_y) = match turn {
                    Turn::FlipLeftRight => (w - 1 - x, y),
                    Turn::Rotate180 => (w - 1 - x, h - 1 - y),
                    Turn::FlipTopBottom => (x, h - 1 - y),
                    Turn::Transpose => (y, x),
                    Turn::Rotate270 => (y, h - 1 - x),
                    Turn::Transverse => (w - 1 - y, h - 1 - x),
                    Turn::Rotate90 => (w - 1 - y, x),
                };
                let at = (from_y * w + from_x) * size;
                data.extend_from_slice(&self.data[at..at + size]);
            }
        }
        Self {
            mode: self.mode,
            width,
            height,
            data,
            colors: self.colors.clone(),
        }
    }

    /// `convert_image_mode(image, "RGB")`: a transparent image goes onto a
    /// white background.
    pub(crate) fn into_rgb(self, transparency: Option<&Transparency>) -> Result<Vec<u8>, Raised> {
        let has_alpha = matches!(self.mode, Mode::Rgba | Mode::GrayAlpha);
        if !has_alpha && transparency.is_none() {
            return Ok(self.opaque());
        }
        let on_white = |[r, g, b, a]: [u8; 4]| [r, g, b].map(|v| blend(a, 255, v));
        Ok(match (self.mode, transparency) {
            (Mode::Rgba, _) => {
                let pixels = self.data.chunks_exact(4);
                pixels
                    .flat_map(|p| on_white([p[0], p[1], p[2], p[3]]))
                    .collect()
            }
            (Mode::GrayAlpha, _) => {
                let pixels = self.data.chunks_exact(2);
                pixels
                    .flat_map(|p| on_white([p[0], p[0], p[0], p[1]]))
                    .collect()
            }
            (Mode::Palette, Some(transparency)) => {
                let mut colors = self.palette();
                match transparency {
                    Transparency::Value(index) => {
                        let color = usize::try_from(*index).ok().and_then(|i| colors.get_mut(i));
                        color.ok_or_else(|| Raised::value("palette index out of range"))?[3] = 0;
                    }
                    Transparency::Alphas(alphas) => {
                        if alphas.len() > 256 {
                            return Err(Raised::value("palette index out of range"));
                        }
                        for (color, &alpha) in colors.iter_mut().zip(alphas) {
                            color[3] = alpha;
                        }
                    }
                    Transparency::Impossible => {
                        return Err(Raised::value(
                            "conversion from P to RGBA not supported in convert_transparent",
                        ))
                    }
                    _ => {
                        return Err(Raised::value(
                            "Transparency for P mode should be bytes or int",
                        ))
                    }
                }
                let colors = colors.map(on_white);
                self.data
                    .iter()
                    .flat_map(|&i| colors[usize::from(i)])
                    .collect()
            }
            (Mode::Cmyk, _) => {
                // CMYK has no way to be transparent.
                self.opaque()
            }
            (_, Some(transparency)) => {
                // One color becomes transparent: white with the background.
                let color = match *transparency {
                    Transparency::Value(v) if self.mode != Mode::Rgb => [v; 3],
                    Transparency::Color(color) if self.mode == Mode::Rgb => color,
                    Transparency::Text(length) => {
                        return Err(Raised::Type(format!(
                            "argument 2 must be sequence of length 3, not {length}"
                        )))
                    }
                    _ => return Err(Raised::value("conversion not supported")),
                };
                let color = color.map(|v| v as u8);
                let mut out = self.opaque();
                for pixel in out.chunks_exact_mut(3) {
                    if pixel == color {
                        pixel.fill(255);
                    }
                }
                out
            }
            (_, None) => self.opaque(),
        })
    }

    fn palette(&self) -> [[u8; 4]; 256] {
        match &self.colors {
            Some(colors) => colors.0,
            None => [[0, 0, 0, 255]; 256],
        }
    }

    /// `im.convert("RGB")`
    fn opaque(self) -> Vec<u8> {
        match self.mode {
            Mode::Rgb => self.data,
            Mode::Bit | Mode::Gray => self.data.iter().flat_map(|&v| [v; 3]).collect(),
            Mode::Gray16 => {
                let pixels = self.data.chunks_exact(2);
                let gray = pixels.map(|p| if p[1] == 0 { p[0] } else { 255 });
                gray.flat_map(|v| [v; 3]).collect()
            }
            Mode::GrayAlpha => {
                let pixels = self.data.chunks_exact(2);
                pixels.flat_map(|p| [p[0]; 3]).collect()
            }
            Mode::Rgba => {
                let pixels = self.data.chunks_exact(4);
                pixels.flat_map(|p| [p[0], p[1], p[2]]).collect()
            }
            Mode::Palette => {
                let colors = self.palette();
                let pixels = self.data.iter().map(|&i| colors[usize::from(i)]);
                pixels.flat_map(|[r, g, b, _]| [r, g, b]).collect()
            }
            Mode::Cmyk => {
                let pixels = self.data.chunks_exact(4);
                pixels
                    .flat_map(|p| {
                        let black = 255 - p[3];
                        [p[0], p[1], p[2]].map(|v| (u32::from(black) - scale(v, black)) as u8)
                    })
                    .collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gray(width: usize, height: usize, data: &[u8]) -> Raster {
        Raster {
            data: data.to_vec(),
            ..Raster::new(Mode::Gray, width, height)
        }
    }

    #[test]
    fn turns() {
        let image = gray(3, 2, b"abcdef");
        for (orientation, size, want) in [
            (2, (3, 2), b"cbafed"),
            (3, (3, 2), b"fedcba"),
            (4, (3, 2), b"defabc"),
            (5, (2, 3), b"adbecf"),
            (6, (2, 3), b"daebfc"),
            (7, (2, 3), b"fcebda"),
            (8, (2, 3), b"cfbead"),
        ] {
            let turned = image.transpose(Turn::of(orientation).unwrap());
            assert_eq!((turned.width, turned.height), size, "{orientation}");
            assert_eq!(turned.data, want, "{orientation}");
        }
        assert_eq!(Turn::of(1), None);
        assert_eq!(Turn::of(9), None);
    }

    #[test]
    fn alpha_goes_onto_white() {
        let image = Raster {
            data: vec![10, 20, 30, 0, 10, 20, 30, 255, 10, 20, 30, 128],
            ..Raster::new(Mode::Rgba, 3, 1)
        };
        let rgb = image.into_rgb(None).unwrap();
        assert_eq!(rgb, [255, 255, 255, 10, 20, 30, 132, 137, 142]);
    }

    #[test]
    fn one_color_is_transparent() {
        let image = gray(3, 1, &[1, 2, 3]);
        // Only the low byte of a 16-bit value counts.
        let rgb = image.into_rgb(Some(&Transparency::Value(0x102))).unwrap();
        assert_eq!(rgb, [1, 1, 1, 255, 255, 255, 3, 3, 3]);
    }

    #[test]
    fn palettes_have_at_most_256_colors() {
        assert!(Colors::new(&[0; 768], 3, [0, 1, 2]).is_ok());
        assert_eq!(
            Colors::new(&[0; 771], 3, [0, 1, 2]),
            Err(Raised::value("invalid palette size"))
        );
        let colors = Colors::new(&[1, 2, 3, 4], 4, [2, 1, 0]).unwrap();
        assert_eq!(colors.0[0], [3, 2, 1, 255]);
        assert_eq!(colors.0[1], [0, 0, 0, 255]);
    }
}

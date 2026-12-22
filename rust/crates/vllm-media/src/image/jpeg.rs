// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! JPEG, the first picture of the file. Follows `PIL/JpegImagePlugin.py` and
//! `JpegDecode.c` of Pillow 13.0.0 (MIT-CMU license, Jeffrey A. Clark and
//! contributors), and libjpeg-turbo 3.2.0 (IJG license and BSD-3-Clause;
//! Thomas G. Lane, D. R. Commander and others) as far as Pillow uses it.
//!
//! libjpeg-turbo repairs what it can and goes on, so a damaged file often
//! still has a picture. Lossless JPEG is the one kind of the reference that
//! is missing here.

mod arithmetic;
mod huffman;
mod markers;
mod plane;
mod scan;
mod transform;

use arithmetic::Arithmetic;
use huffman::{Huffman, Table};
use markers::{Frame, Markers, Reached, Selection, Source, Step, Stop};
use plane::Plane;
use scan::Scan;

use super::exif::Xmp;
use super::file::{u16be, u32be, File, Raised};
use super::raster::{Mode, Raster};
use super::{truncated, Info, Reader};

pub(super) const MAGIC: &[u8] = b"\xff\xd8\xff";

pub(super) struct Jpeg<'a> {
    data: &'a [u8],
    size: (u32, u32),
    mode: Mode,
    /// Whether the header ends with the start of a scan.
    has_scan: bool,
    /// The error of the first try, if a second one fails the same way.
    failed: Option<Raised>,
    raster: Option<Raster>,
    info: Info,
}

impl<'a> Jpeg<'a> {
    pub(super) fn open(data: &'a [u8]) -> Result<Self, Raised> {
        let mut file = File::new(data);
        file.read(MAGIC.len());
        let mut header = Header::default();
        let mut info = Info::default();
        // The last byte of the start may be the first one of a marker.
        let mut at_marker = true;
        let has_scan = loop {
            if !at_marker {
                match file.byte() {
                    None => break false,
                    Some(byte) => at_marker = byte == 0xff,
                }
                continue;
            }
            let Some(marker) = file.byte() else {
                break false;
            };
            at_marker = false;
            match marker {
                0xff => at_marker = true,
                0x00 | 0xc8 | 0xd0..=0xd9 | 0xf0..=0xfd => {}
                0xc0..=0xfe => {
                    header.segment(marker, &mut file, &mut info)?;
                    if marker == 0xda {
                        break true;
                    }
                }
                _ => return Err(Raised::syntax("no marker found")),
            }
        };
        if !header.has_density && info.notes.density_has_no_end() {
            return Err(Raised::Index);
        }
        let mode = match header.mode {
            Some(mode) if header.size.0 > 0 && header.size.1 > 0 => mode,
            _ => return Err(Raised::syntax("not identified by this driver")),
        };
        Ok(Self {
            data,
            size: header.size,
            mode,
            has_scan,
            failed: None,
            raster: None,
            info,
        })
    }
}

/// What `JpegImageFile._open` collects.
#[derive(Default)]
struct Header<'a> {
    size: (u32, u32),
    mode: Option<Mode>,
    has_density: bool,
    /// Parts of a color profile.
    profile: Vec<&'a [u8]>,
}

impl<'a> Header<'a> {
    fn segment(&mut self, marker: u8, file: &mut File<'a>, info: &mut Info) -> Result<(), Raised> {
        let length = usize::from(u16be(file.read(2), 0)?);
        let content = file.read_all(length.saturating_sub(2))?;
        match marker {
            0xc4 | 0xcc | 0xda | 0xdc | 0xdd | 0xdf | 0xfe => {}
            0xdb => {
                let mut rest = content;
                while let Some(kind) = rest.first() {
                    let size = if kind >> 4 == 0 { 65 } else { 129 };
                    rest = rest
                        .get(size..)
                        .ok_or_else(|| Raised::syntax("bad quantization table marker"))?;
                }
            }
            0xe0..=0xef => self.application(marker, content, info)?,
            _ => {
                self.size = (u16be(content, 3)?.into(), u16be(content, 1)?.into());
                if content[0] != 8 {
                    return Err(Raised::syntax("cannot handle so many bits"));
                }
                self.mode = Some(match content.get(5).ok_or(Raised::Index)? {
                    1 => Mode::Gray,
                    3 => Mode::Rgb,
                    4 => Mode::Cmyk,
                    _ => return Err(Raised::syntax("cannot handle so many layers")),
                });
                if let Some(first) = self.profile.iter().min() {
                    first.get(13).ok_or(Raised::Index)?;
                    self.profile.clear();
                }
                if content.len() % 3 != 0 {
                    return Err(Raised::Index);
                }
            }
        }
        Ok(())
    }

    /// `APP`
    fn application(
        &mut self,
        marker: u8,
        content: &'a [u8],
        info: &mut Info,
    ) -> Result<(), Raised> {
        const XMP: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
        match marker {
            0xe0 if content.starts_with(b"JFIF") => {
                u16be(content, 5)?;
                if content.len() >= 12 && matches!(content[7], 1 | 2) {
                    self.has_density = true;
                }
            }
            0xe1 if content.starts_with(b"Exif\0\0") => match &mut info.notes.exif {
                Some(exif) => exif.extend_from_slice(&content[6..]),
                None => info.notes.exif = Some(content.to_vec()),
            },
            0xe1 if content.starts_with(XMP) => {
                info.notes.xmp = Some(Xmp::Bytes(content[XMP.len()..].to_vec()));
            }
            0xe2 if content.starts_with(b"FPXR\0") => {}
            0xe2 if content.starts_with(b"ICC_PROFILE\0") => self.profile.push(content),
            0xed if content.starts_with(b"Photoshop 3.0\0") => photoshop(content)?,
            0xee if content.starts_with(b"Adobe") => {
                u16be(content, 5)?;
            }
            _ => {}
        }
        Ok(())
    }
}

/// The resources of Photoshop: only whether Pillow gets through them.
fn photoshop(content: &[u8]) -> Result<(), Raised> {
    let mut at = 14;
    while content.get(at..at + 4) == Some(b"8BIM") {
        if u16be(content, at + 4).is_err() {
            break;
        }
        at += 6;
        let name = *content.get(at).ok_or(Raised::Index)?;
        at += 1 + usize::from(name);
        at += at & 1;
        let Ok(size) = u32be(content, at) else {
            break;
        };
        at += 4 + size as usize;
        at += at & 1;
    }
    Ok(())
}

impl Reader for Jpeg<'_> {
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
        if let Some(raised) = &self.failed {
            return Err(raised.clone());
        }
        if !self.has_scan {
            return Err(Raised::os("cannot load this image"));
        }
        let mut decoder = Decoder::new(self.data);
        let result = loop {
            if !decoder.source.feed() {
                let raised = truncated(decoder.source.left());
                return Err(self.failed.insert(raised).clone());
            }
            match decoder.run() {
                Err(Stop::Suspended) => {}
                result => break result,
            }
        };
        if result == Err(Stop::Lossless) {
            let raised = Raised::os("lossless JPEG is not supported");
            return Err(self.failed.insert(raised).clone());
        }
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let mut raster = Raster::new(self.mode, width, height);
        decoder.picture(&mut raster);
        self.raster = Some(raster);
        result.map_err(|_| Raised::os("broken data stream when reading image file"))
    }

    fn into_parts(self: Box<Self>) -> (Raster, Info) {
        let raster = self
            .raster
            .unwrap_or_else(|| Raster::new(Mode::Gray, self.size.0 as usize, self.size.1 as usize));
        (raster, self.info)
    }
}

/// How far the decoder is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Header,
    /// Reads all the scans into memory.
    Scans,
    /// Reads the only scan and makes samples of it at once.
    Picture,
    End,
}

#[derive(Debug)]
enum Entropy {
    Huffman(Box<Huffman>),
    Arithmetic(Box<Arithmetic>),
}

/// The scan being read, and the next MCU of it.
#[derive(Debug)]
struct Current {
    scan: Scan,
    entropy: Entropy,
    x: usize,
    y: usize,
}

/// `jpeg_decompress_struct`
#[derive(Debug)]
struct Decoder<'a> {
    source: Source<'a>,
    markers: Markers,
    phase: Phase,
    first: Selection,
    planes: Vec<Plane>,
    current: Option<Current>,
    scans: usize,
    /// The last row of MCUs before the data ended too early.
    good_row: usize,
    /// Rows of the picture that can be shown.
    rows: usize,
}

impl<'a> Decoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            source: Source::new(data),
            markers: Markers::new(),
            phase: Phase::Header,
            first: Selection::default(),
            planes: Vec::new(),
            current: None,
            scans: 0,
            good_row: 0,
            rows: 0,
        }
    }

    fn frame(&self) -> Step<&Frame> {
        self.markers.frame.as_ref().ok_or(Stop::Broken)
    }

    /// `ImagingJpegDecode`
    fn run(&mut self) -> Step<()> {
        if self.phase == Phase::Header {
            self.first = loop {
                match self.markers.read(&mut self.source)? {
                    Reached::Scan(selection) => break selection,
                    // A file with nothing but tables; a picture may follow.
                    Reached::End if self.markers.frame.is_none() => self.markers.restart(),
                    Reached::End => return Err(Stop::Broken),
                }
            };
            self.phase = self.start()?;
        }
        if self.phase == Phase::Scans {
            loop {
                if self.current.is_some() {
                    self.read_scan(false)?;
                }
                match self.markers.read(&mut self.source)? {
                    Reached::Scan(selection) => self.start_scan(&selection)?,
                    Reached::End => break,
                }
            }
            self.finish_scans()?;
            self.phase = Phase::End;
            return Ok(());
        }
        if self.phase == Phase::Picture {
            self.read_scan(true)?;
            self.rows = self.frame()?.height;
            self.phase = Phase::End;
        }
        // `jpeg_finish_decompress`. The picture is complete, so nobody waits
        // for the end of the file.
        match self.markers.read(&mut self.source) {
            Ok(Reached::End) | Err(Stop::Suspended) => Ok(()),
            Ok(Reached::Scan(_)) => Err(Stop::Broken),
            Err(stop) => Err(stop),
        }
    }

    /// `initial_setup` and `jinit_master_decompress`
    fn start(&mut self) -> Step<Phase> {
        let frame = self.markers.frame.as_ref().ok_or(Stop::Broken)?;
        let valid = |factor: usize| (1..=4).contains(&factor);
        if frame.width.max(frame.height) > 65500
            || frame.components.len() > 10
            || !frame.components.iter().all(|c| valid(c.h) && valid(c.v))
        {
            return Err(Stop::Broken);
        }
        if frame.lossless {
            let Selection {
                start, end, high, ..
            } = self.first;
            let valid = !frame.arithmetic && (1..=7).contains(&start) && end == 0 && high == 0;
            return Err(if valid { Stop::Lossless } else { Stop::Broken });
        }
        let scans = frame.progressive || self.first.components.len() < frame.components.len();
        for component in &frame.components {
            self.planes.push(Plane::new(frame, component, scans)?);
        }
        if !frame.arithmetic && !frame.progressive {
            for (i, chroma) in [false, true].into_iter().enumerate() {
                for (tables, ac) in [(&mut self.markers.dc, false), (&mut self.markers.ac, true)] {
                    tables[i].get_or_insert_with(|| Box::new(Table::standard(ac, chroma)));
                }
            }
        }
        let first = std::mem::take(&mut self.first);
        self.start_scan(&first)?;
        Ok(if scans { Phase::Scans } else { Phase::Picture })
    }

    /// `start_input_pass`
    fn start_scan(&mut self, selection: &Selection) -> Step<()> {
        self.scans += 1;
        let frame = self.markers.frame.as_ref().ok_or(Stop::Broken)?;
        let scan = Scan::new(frame, &self.markers, &self.planes, selection)?;
        for &at in &selection.components {
            let plane = &mut self.planes[at];
            if plane.quant.is_none() {
                let index = usize::from(frame.components[at].quant_table);
                let table = self.markers.quant.get(index).and_then(Option::as_ref);
                plane.quant = Some(table.ok_or(Stop::Broken)?.clone());
            }
            if scan.progressive {
                let accuracy = &mut plane.accuracy;
                for i in scan.start.min(1)..=scan.end.max(9) {
                    accuracy.before[i] = if self.scans > 1 { accuracy.now[i] } else { 0 };
                }
                accuracy.now[scan.start..=scan.end].fill(scan.low as i32);
            }
        }
        let entropy = if frame.arithmetic {
            Entropy::Arithmetic(Box::new(Arithmetic::new(&scan, &self.markers)))
        } else {
            Entropy::Huffman(Box::new(Huffman::new(&scan, &self.markers)?))
        };
        self.current = Some(Current {
            scan,
            entropy,
            x: 0,
            y: 0,
        });
        Ok(())
    }

    /// `consume_data`, or with `show` `decompress_onepass`: the rest of the
    /// scan.
    fn read_scan(&mut self, show: bool) -> Step<()> {
        let current = self.current.as_mut().ok_or(Stop::Broken)?;
        let Current {
            scan,
            entropy,
            x,
            y,
        } = current;
        let mut buffer = [[0i16; 64]; 10];
        let count = scan.slots.len();
        while *y < scan.high_mcus {
            let group = *y / scan.rows_per_group;
            while *x < scan.wide {
                let insufficient = match entropy {
                    Entropy::Huffman(huffman) => huffman.insufficient,
                    Entropy::Arithmetic(_) => false,
                };
                if !insufficient {
                    self.good_row = group;
                }
                let blocks = if show {
                    buffer = [[0; 64]; 10];
                    &mut buffer[..count]
                } else if let [slot] = &scan.slots[..] {
                    let place = scan.place(slot, *x, *y);
                    std::slice::from_mut(self.planes[slot.plane].block(place))
                } else {
                    for (slot, block) in scan.slots.iter().zip(&mut buffer) {
                        *block = *self.planes[slot.plane].block(scan.place(slot, *x, *y));
                    }
                    &mut buffer[..count]
                };
                match entropy {
                    Entropy::Huffman(huffman) => huffman.decode(&mut self.source, scan, blocks)?,
                    Entropy::Arithmetic(coder) => coder.decode(&mut self.source, scan, blocks)?,
                }
                for (slot, block) in scan.slots.iter().zip(&buffer) {
                    let place = scan.place(slot, *x, *y);
                    let plane = &mut self.planes[slot.plane];
                    if show {
                        if place.0 < plane.blocks_wide && place.1 < plane.blocks_high {
                            plane.put(place, block);
                        }
                    } else if count > 1 {
                        *plane.block(place) = *block;
                    }
                }
                *x += 1;
            }
            *x = 0;
            *y += 1;
            if show {
                let frame = self.markers.frame.as_ref().ok_or(Stop::Broken)?;
                let groups = *y / scan.rows_per_group;
                // The last row of samples waits for the ones below.
                let waits = usize::from(self.planes.iter().any(Plane::looks_below));
                self.rows = (8 * groups).saturating_sub(waits) * frame.largest().1;
            }
        }
        self.current = None;
        Ok(())
    }

    /// The samples of all the scans, `start_output_pass`
    fn finish_scans(&mut self) -> Step<()> {
        let frame = self.markers.frame.as_ref().ok_or(Stop::Broken)?;
        let mcu_rows = frame.height.div_ceil(8 * frame.largest().1);
        if self.scans == 1 {
            for plane in &mut self.planes {
                plane.accuracy.before = [-1; 64];
            }
        }
        let useful: Option<Vec<bool>> = self.planes.iter().map(Plane::can_be_smoothed).collect();
        let smooth = frame.progressive && useful.is_some_and(|useful| useful.contains(&true));
        for plane in &mut self.planes {
            if smooth {
                plane.finish_smoothly(mcu_rows, self.good_row);
            } else {
                plane.finish();
            }
        }
        self.rows = frame.height;
        Ok(())
    }

    /// Colors of the rows that are ready; the others stay as they are.
    fn picture(&self, raster: &mut Raster) {
        let Some(frame) = &self.markers.frame else {
            return;
        };
        if (frame.width, frame.height) != (raster.width, raster.height)
            || frame.components.len() != raster.mode.bytes()
        {
            return;
        }
        let ids: Vec<u8> = frame.components.iter().map(|c| c.id).collect();
        // `default_decompress_parms`
        let luma = match (raster.mode, self.markers.jfif, self.markers.adobe) {
            (Mode::Gray, ..) | (Mode::Cmyk, _, None | Some(0)) | (Mode::Rgb, false, Some(0)) => {
                false
            }
            (Mode::Rgb, false, None) => ids != *b"RGB",
            _ => true,
        };
        let mut rows = vec![vec![0u8; frame.width]; self.planes.len()];
        for y in 0..self.rows.min(frame.height) {
            for (plane, row) in self.planes.iter().zip(&mut rows) {
                plane.row(y, row);
            }
            let out = raster.row(y).chunks_exact_mut(rows.len());
            for (x, pixel) in out.enumerate() {
                for (to, row) in pixel.iter_mut().zip(&rows) {
                    *to = row[x];
                }
                if luma {
                    let color = to_rgb(pixel[0], pixel[1], pixel[2]);
                    pixel[..3].copy_from_slice(&color);
                    // With black as a fourth color these are the other three,
                    // which Pillow turns around below.
                } else if pixel.len() == 4 {
                    pixel[..3].iter_mut().for_each(|v| *v = 255 - *v);
                }
                if let Some(black) = pixel.get_mut(3) {
                    *black = 255 - *black;
                }
            }
        }
    }
}

/// `ycc_rgb_convert`
fn to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let (y, cb, cr) = (i32::from(y), i32::from(cb) - 128, i32::from(cr) - 128);
    [
        y + ((91881 * cr + 32768) >> 16),
        y + ((-22554 * cb - 46802 * cr + 32768) >> 16),
        y + ((116130 * cb + 32768) >> 16),
    ]
    .map(|v| v.clamp(0, 255) as u8)
}

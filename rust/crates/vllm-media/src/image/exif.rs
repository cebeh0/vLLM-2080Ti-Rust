// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The orientation of a photo. Follows `Image.getexif` (`PIL/Image.py`),
//! `ImageOps.exif_transpose`, `ImageFileDirectory_v2` (`TiffImagePlugin.py`)
//! and `TiffTags.py` of Pillow 13.0.0 (MIT-CMU license, Jeffrey A. Clark and
//! contributors).
//!
//! The reference turns an image with `exif_transpose` and ignores whatever
//! goes wrong in it. That function also writes the EXIF block again without
//! the orientation, and if one of the other tags cannot be written, the turned
//! image is lost with the error and the photo stays as it is. So
//! [`Notes::turn`] has to know whether all of the tags can be written.

use std::collections::BTreeMap;

use super::raster::Turn;

const ORIENTATION: u16 = 274;
const X_RESOLUTION: u16 = 282;
const RESOLUTION_UNIT: u16 = 296;
const STRIP_OFFSETS: u16 = 273;
const PHOTOMETRIC: u16 = 262;
const EXIF: u16 = 34665;
const GPS: u16 = 34853;
const INTEROP: u16 = 40965;

/// Types of a tag.
mod kind {
    pub(super) const BYTE: u16 = 1;
    pub(super) const ASCII: u16 = 2;
    pub(super) const SHORT: u16 = 3;
    pub(super) const LONG: u16 = 4;
    pub(super) const RATIONAL: u16 = 5;
    pub(super) const SIGNED_BYTE: u16 = 6;
    pub(super) const UNDEFINED: u16 = 7;
    pub(super) const SIGNED_SHORT: u16 = 8;
    pub(super) const SIGNED_LONG: u16 = 9;
    pub(super) const SIGNED_RATIONAL: u16 = 10;
    pub(super) const FLOAT: u16 = 11;
    pub(super) const DOUBLE: u16 = 12;
    pub(super) const IFD: u16 = 13;
    pub(super) const LONG8: u16 = 16;
}

/// What an image says about itself besides its pixels (`info` in Pillow), as
/// far as the orientation needs it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Notes {
    /// `exif`
    pub(crate) exif: Option<Vec<u8>>,
    /// `Raw profile type exif`, a text chunk of PNG
    pub(crate) raw_profile: Option<String>,
    /// `XML:com.adobe.xmp`, a text chunk of PNG
    pub(crate) xmp_text: Option<String>,
    /// `xmp`
    pub(crate) xmp: Option<Xmp>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Xmp {
    Bytes(Vec<u8>),
    /// A text chunk with this name, where Pillow expects bytes.
    Text {
        empty: bool,
    },
}

/// An exception somewhere in `exif_transpose`: the photo stays as it is.
struct Failed;

impl Notes {
    /// How `exif_transpose` turns the image, if it does.
    pub(crate) fn turn(&self) -> Option<Turn> {
        self.try_turn().unwrap_or(None)
    }

    /// `JpegImageFile._read_dpi_from_exif` takes a resolution that is a text
    /// for a fraction. If that has a first part but no second one, or not even
    /// a first one, the file counts as no JPEG.
    pub(crate) fn density_has_no_end(&self) -> bool {
        let Some(exif) = &self.exif else {
            return false;
        };
        let Ok(Some((block, start))) = Block::open(exif) else {
            return false;
        };
        let tags = block.entries(start);
        tags.contains_key(&RESOLUTION_UNIT)
            && match tags.get(&X_RESOLUTION) {
                Some((kind::BYTE | kind::UNDEFINED, bytes)) => bytes.len() < 2,
                Some((kind::ASCII, text)) => {
                    let text = text.strip_suffix(b"\0").unwrap_or(text);
                    text.is_empty() || matches!(text[..], [b'0'..=b'9'])
                }
                _ => false,
            }
    }

    fn try_turn(&self) -> Result<Option<Turn>, Failed> {
        let block = match (&self.exif, &self.raw_profile) {
            (Some(exif), _) => Some(exif.clone()),
            (None, Some(profile)) => Some(raw_profile(profile)?),
            (None, None) => None,
        };
        let mut tags = match &block {
            Some(block) => Block::read(block)?,
            None => None,
        };
        let orientation = match tags.as_mut().and_then(|t| t.tags.remove(&ORIENTATION)) {
            // A tag of its own length 1 has a single value.
            Some(Item::One(value)) => value.as_small_int(),
            Some(_) => None,
            None => self.xmp_orientation()?,
        };
        let turn = orientation.and_then(Turn::of);
        if turn.is_some() {
            if let Some(tags) = tags {
                tags.write()?;
            }
        }
        Ok(turn)
    }

    fn xmp_orientation(&self) -> Result<Option<i64>, Failed> {
        let text = match (&self.xmp_text, &self.xmp) {
            (Some(text), _) if !text.is_empty() => text.as_bytes(),
            (_, Some(Xmp::Bytes(bytes))) => bytes,
            (_, Some(Xmp::Text { empty: false })) => return Err(Failed),
            _ => return Ok(None),
        };
        // tiff:Orientation(="|>)([0-9])
        const NAME: &[u8] = b"tiff:Orientation";
        let found = text.windows(NAME.len()).enumerate().find_map(|(at, part)| {
            let rest = (part == NAME).then(|| &text[at + NAME.len()..])?;
            let rest = rest
                .strip_prefix(b"=\"")
                .or_else(|| rest.strip_prefix(b">"))?;
            rest.first().filter(|digit| digit.is_ascii_digit())
        });
        Ok(found.map(|digit| i64::from(digit - b'0')))
    }
}

/// ImageMagick's way to keep EXIF in a PNG: three lines, then hex digits.
fn raw_profile(text: &str) -> Result<Vec<u8>, Failed> {
    let digits: String = text.split('\n').skip(3).collect();
    // `bytes.fromhex` allows blanks between the bytes, not inside of them.
    let mut digits = digits.bytes().peekable();
    let mut out = Vec::new();
    loop {
        while digits.next_if(|b| matches!(b, b' ' | 9..=13)).is_some() {}
        let Some(high) = digits.next() else {
            return Ok(out);
        };
        let low = digits.next().ok_or(Failed)?;
        let digit = |b: u8| char::from(b).to_digit(16).ok_or(Failed);
        out.push((digit(high)? << 4 | digit(low)?) as u8);
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Value {
    Bytes(Vec<u8>),
    Text(Vec<u8>),
    Int(i128),
    Float(f64),
    Ratio(i64, i64),
}

impl Value {
    /// The orientation this value is equal to.
    fn as_small_int(&self) -> Option<i64> {
        (2..=8).find(|&n| match *self {
            Self::Int(v) => v == i128::from(n),
            Self::Float(v) => v == n as f64,
            Self::Ratio(a, b) => b != 0 && a == n * b,
            _ => false,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Item {
    One(Value),
    Many(Vec<Value>),
    Tags(BTreeMap<u16, Item>),
}

/// `ImageFileDirectory_v2`, read
struct Block<'a> {
    data: &'a [u8],
    little: bool,
    tags: BTreeMap<u16, Item>,
}

impl<'a> Block<'a> {
    /// `Exif.load`; `None` without any data.
    fn read(block: &'a [u8]) -> Result<Option<Self>, Failed> {
        let Some((mut block, start)) = Self::open(block)? else {
            return Ok(None);
        };
        block.tags = block.directory(start, None)?;
        Ok(Some(block))
    }

    /// The header, and where the first directory is.
    fn open(block: &'a [u8]) -> Result<Option<(Self, u64)>, Failed> {
        const PREFIX: &[u8] = b"Exif\0\0";
        let data = block.strip_prefix(PREFIX).unwrap_or(block);
        let data = data.strip_prefix(PREFIX).unwrap_or(data);
        if data.is_empty() {
            return Ok(None);
        }
        let little = match data.get(..4) {
            Some(b"II\x2a\0" | b"II\0\x2a") => true,
            Some(b"MM\0\x2a" | b"MM\x2a\0" | b"MM\0\x2b") => false,
            // BigTIFF needs a longer header than the 8 bytes Pillow reads.
            _ => return Err(Failed),
        };
        let block = Self {
            data,
            little,
            tags: BTreeMap::new(),
        };
        let start = block.uint(data.get(4..8).ok_or(Failed)?);
        Ok(Some((block, start)))
    }

    fn uint(&self, bytes: &[u8]) -> u64 {
        let add = |all: u64, &byte: &u8| all << 8 | u64::from(byte);
        if self.little {
            bytes.iter().rev().fold(0, add)
        } else {
            bytes.iter().fold(0, add)
        }
    }

    /// `ImageFileDirectory_v2.load`: type and data of each tag
    fn entries(&self, offset: u64) -> BTreeMap<u16, (u16, &'a [u8])> {
        let part = |at: u64, size: usize| {
            let at = usize::try_from(at).ok()?;
            self.data.get(at..at.checked_add(size)?)
        };
        let mut raw = BTreeMap::new();
        let count = part(offset, 2).map_or(0, |b| self.uint(b));
        let mut total = 0u64;
        for i in 0..count {
            // The end of the data ends the list, but keeps what was read.
            let Some(entry) = part(offset + 2 + 12 * i, 12) else {
                break;
            };
            let tag = self.uint(&entry[..2]) as u16;
            let kind = self.uint(&entry[2..4]) as u16;
            let unit = match kind {
                kind::BYTE | kind::ASCII | kind::SIGNED_BYTE | kind::UNDEFINED => 1,
                kind::SHORT | kind::SIGNED_SHORT => 2,
                kind::LONG | kind::SIGNED_LONG | kind::FLOAT | kind::IFD => 4,
                kind::RATIONAL | kind::SIGNED_RATIONAL | kind::DOUBLE | kind::LONG8 => 8,
                _ => continue,
            };
            if raw.contains_key(&tag) {
                continue;
            }
            let size = self.uint(&entry[4..8]) * unit;
            let data = if size > 4 {
                total += size;
                if total > self.data.len() as u64 {
                    continue;
                }
                match part(self.uint(&entry[8..]), size as usize) {
                    Some(data) => data,
                    None => break,
                }
            } else {
                &entry[8..8 + size as usize]
            };
            if !data.is_empty() {
                raw.insert(tag, (kind, data));
            }
        }
        raw
    }

    /// The tags of a directory, unpacked.
    fn directory(&self, offset: u64, group: Option<u16>) -> Result<BTreeMap<u16, Item>, Failed> {
        let mut tags = BTreeMap::new();
        for (tag, (kind, data)) in self.entries(offset) {
            let values = self.unpack(kind, data);
            // `KeyError`: too many values for this tag are not kept at all.
            let one = matches!(info(tag, group).1, Some(1)) || kind == kind::BYTE;
            if tag == PHOTOMETRIC && one && values.len() != 1 {
                return Err(Failed);
            }
            tags.insert(tag, stored(tag, kind, values, group));
        }
        Ok(tags)
    }

    fn unpack(&self, kind: u16, data: &[u8]) -> Vec<Value> {
        let ints = |size: usize| data.chunks_exact(size).map(|b| self.uint(b));
        match kind {
            kind::BYTE | kind::UNDEFINED => vec![Value::Bytes(data.to_vec())],
            kind::ASCII => {
                let text = data.strip_suffix(b"\0").unwrap_or(data);
                vec![Value::Text(text.to_vec())]
            }
            kind::SHORT => ints(2).map(|v| Value::Int(v.into())).collect(),
            kind::LONG | kind::IFD => ints(4).map(|v| Value::Int(v.into())).collect(),
            kind::LONG8 => ints(8).map(|v| Value::Int(v.into())).collect(),
            kind::SIGNED_BYTE => ints(1).map(|v| Value::Int((v as i8).into())).collect(),
            kind::SIGNED_SHORT => ints(2).map(|v| Value::Int((v as i16).into())).collect(),
            kind::SIGNED_LONG => ints(4).map(|v| Value::Int((v as i32).into())).collect(),
            kind::FLOAT => ints(4)
                .map(|v| Value::Float(f32::from_bits(v as u32).into()))
                .collect(),
            kind::DOUBLE => ints(8).map(|v| Value::Float(f64::from_bits(v))).collect(),
            _ => data
                .chunks_exact(8)
                .map(|b| {
                    let (a, b) = (self.uint(&b[..4]) as u32, self.uint(&b[4..]) as u32);
                    if kind == kind::RATIONAL {
                        Value::Ratio(a.into(), b.into())
                    } else {
                        Value::Ratio((a as i32).into(), (b as i32).into())
                    }
                })
                .collect(),
        }
    }

    /// `Exif.tobytes`: fails where Pillow cannot write a tag.
    fn write(mut self) -> Result<(), Failed> {
        for tag in [EXIF, GPS] {
            if let Some(item) = self.tags.get(&tag) {
                let mut part = self.linked(item, tag)?;
                if tag == EXIF {
                    if let Some(item) = part.get(&INTEROP) {
                        let inner = self.linked(item, INTEROP)?;
                        part.insert(INTEROP, Item::Tags(inner));
                    }
                }
                self.tags.insert(tag, Item::Tags(part));
            }
        }
        write(self.tags, None, 8).map(|_| ())
    }

    /// `Exif._get_ifd_dict`: the directory a tag points to.
    fn linked(&self, item: &Item, group: u16) -> Result<BTreeMap<u16, Item>, Failed> {
        match item {
            Item::One(Value::Int(offset)) => match u64::try_from(*offset) {
                Ok(offset) => self.directory(offset, Some(group)),
                Err(_) => Err(Failed),
            },
            // `seek` takes nothing but a whole number.
            _ => Ok(BTreeMap::new()),
        }
    }
}

/// `ImageFileDirectory_v2._setitem`, the part that decides between one value
/// and several.
fn stored(tag: u16, kind: u16, mut values: Vec<Value>, group: Option<u16>) -> Item {
    for value in &mut values {
        if kind == kind::RATIONAL {
            if let Value::Int(v) = *value {
                *value = Value::Float(v as f64);
            }
        }
        if let Value::Text(text) = value {
            if kind == kind::UNDEFINED {
                *value = Value::Bytes(std::mem::take(text));
            } else if let Some(number) = name_of_a_value(tag, group, text) {
                *value = Value::Int(number);
            }
        }
    }
    let length = info(tag, group).1;
    if length == Some(1) || kind == kind::BYTE || (length.is_none() && values.len() == 1) {
        Item::One(values.swap_remove(0))
    } else {
        Item::Many(values)
    }
}

/// `ImageFileDirectory_v2.tobytes`: the number of bytes it writes.
fn write(tags: BTreeMap<u16, Item>, group: Option<u16>, offset: usize) -> Result<usize, Failed> {
    let head = 2 + 12 * tags.len() + 4;
    let mut end = offset + head;
    let mut strips = None;
    for (tag, item) in tags {
        let (kind, values) = match item {
            Item::Tags(inner) => {
                let size = write(inner, Some(tag), end)?;
                end += if size > 4 { size.div_ceil(2) * 2 } else { 0 };
                continue;
            }
            Item::One(value) => (
                kind_of(tag, group, std::slice::from_ref(&value)),
                vec![value],
            ),
            Item::Many(values) => (kind_of(tag, group, &values), values),
        };
        let values = match stored(tag, kind, values, group) {
            Item::One(value) => vec![value],
            Item::Many(values) => values,
            Item::Tags(_) => return Err(Failed),
        };
        let size = write_values(kind, &values)?;
        if tag == STRIP_OFFSETS {
            strips = Some((kind, values, size));
        }
        if size > 4 {
            end += size.div_ceil(2) * 2;
        }
    }
    // The offsets of the strips move behind the directory.
    if let Some((kind, values, size)) = strips {
        let largest = values.iter().map(|value| match value {
            Value::Int(v) => *v,
            _ => 0,
        });
        let limit = match kind {
            kind::SHORT if size > 4 => 0xffff,
            _ => 0xffff_ffff,
        };
        if largest.max().unwrap_or(0) + end as i128 > limit {
            return Err(Failed);
        }
    }
    Ok(end - offset)
}

/// The type Pillow writes a tag with: the one of its table, else one that
/// fits the values.
fn kind_of(tag: u16, group: Option<u16>, values: &[Value]) -> u16 {
    if let Some(kind) = info(tag, group).0 {
        return kind;
    }
    let all = |test: fn(&Value) -> bool| values.iter().all(test);
    if all(|v| matches!(v, Value::Ratio(..))) {
        let negative = |v: &Value| match *v {
            // Also without a denominator, which is no number to Pillow.
            Value::Ratio(a, 0) => a < 0,
            Value::Ratio(a, b) => (a < 0) != (b < 0) && a != 0,
            _ => false,
        };
        if values.iter().any(negative) {
            kind::SIGNED_RATIONAL
        } else {
            kind::RATIONAL
        }
    } else if all(|v| matches!(v, Value::Int(_))) {
        if all(|v| matches!(v, Value::Int(0..=0xffff))) {
            kind::SHORT
        } else if all(|v| matches!(v, Value::Int(-0x7fff..=0x7fff))) {
            kind::SIGNED_SHORT
        } else if all(|v| matches!(v, Value::Int(0..))) {
            kind::LONG
        } else {
            kind::SIGNED_LONG
        }
    } else if all(|v| matches!(v, Value::Float(_))) {
        kind::DOUBLE
    } else if all(|v| matches!(v, Value::Text(_))) {
        kind::ASCII
    } else if all(|v| matches!(v, Value::Bytes(_))) {
        kind::BYTE
    } else {
        kind::UNDEFINED
    }
}

/// The writers of `TiffImagePlugin.py`: the number of bytes, or an error.
fn write_values(kind: u16, values: &[Value]) -> Result<usize, Failed> {
    let whole = |unit: usize, range: std::ops::RangeInclusive<i128>| {
        let fits = |v: &Value| matches!(v, Value::Int(v) if range.contains(v));
        if values.iter().all(fits) {
            Ok(unit * values.len())
        } else {
            Err(Failed)
        }
    };
    let single = || match values {
        [value] => Ok(value),
        _ => Err(Failed),
    };
    // `int(IFDRational)`
    let rounded = |a: i64, b: i64| if b == 0 { Err(Failed) } else { Ok(a / b) };
    match kind {
        kind::BYTE => match single()? {
            Value::Bytes(bytes) => Ok(bytes.len()),
            Value::Int(0..=255) => Ok(1),
            Value::Ratio(a, b) if (0..=255).contains(&rounded(*a, *b)?) => Ok(1),
            _ => Err(Failed),
        },
        kind::ASCII => match single()? {
            Value::Bytes(text) | Value::Text(text) => Ok(text.len() + 1),
            Value::Int(v) => Ok(v.to_string().len() + 1),
            _ => Err(Failed),
        },
        kind::UNDEFINED => match single()? {
            Value::Bytes(bytes) => Ok(bytes.len()),
            Value::Int(v) => Ok(v.to_string().len()),
            Value::Ratio(a, b) => Ok(rounded(*a, *b)?.to_string().len()),
            _ => Err(Failed),
        },
        kind::SHORT => whole(2, 0..=0xffff),
        kind::LONG => whole(4, 0..=0xffff_ffff),
        kind::SIGNED_SHORT => whole(2, -0x8000..=0x7fff),
        kind::SIGNED_LONG => whole(4, -0x8000_0000..=0x7fff_ffff),
        kind::DOUBLE => {
            let number = |v: &Value| !matches!(v, Value::Bytes(_) | Value::Text(_));
            if values.iter().all(number) {
                Ok(8 * values.len())
            } else {
                Err(Failed)
            }
        }
        kind::RATIONAL => {
            let fits = |v: &Value| match *v {
                Value::Float(v) => v >= 0.0,
                Value::Ratio(a, 0) => a >= 0,
                Value::Ratio(a, b) => a == 0 || (a < 0) == (b < 0),
                _ => false,
            };
            if values.iter().all(fits) {
                Ok(8 * values.len())
            } else {
                Err(Failed)
            }
        }
        kind::SIGNED_RATIONAL => {
            let fits = |v: &Value| match *v {
                Value::Int(_) => true,
                Value::Float(v) => v.is_finite(),
                Value::Ratio(a, 0) => a <= 0x7fff_ffff,
                Value::Ratio(..) => true,
                _ => false,
            };
            if values.iter().all(fits) {
                Ok(8 * values.len())
            } else {
                Err(Failed)
            }
        }
        _ => Err(Failed),
    }
}

/// Type and number of values of a tag (`TiffTags.lookup`).
fn info(tag: u16, group: Option<u16>) -> (Option<u16>, Option<u8>) {
    use kind::*;
    let (kind, length) = match (group, tag) {
        (None, 254 | 256 | 257 | 278 | 288 | 289 | 292 | 293 | 322 | 323 | 513 | 514) => (LONG, 1),
        (None, 32997 | 32998 | 34665 | 34853 | 40965) => (LONG, 1),
        (None, 45057 | 45060 | 45313 | 45569 | 45572) => (LONG, 1),
        (None, 273 | 279 | 324 | 325 | 330 | 519..=521 | 50838) => (LONG, 0),
        (None, 255 | 259 | 262..=266 | 274 | 277 | 284 | 290 | 296 | 317) => (SHORT, 1),
        (None, 332 | 334 | 512 | 515 | 531 | 32995 | 50741) => (SHORT, 1),
        (None, 258 | 280 | 281 | 291 | 301 | 320 | 336 | 338 | 339) => (SHORT, 0),
        (None, 517 | 518 | 32996) => (SHORT, 0),
        (None, 297 | 321 | 530) => (SHORT, 2),
        (None, 342) => (SHORT, 6),
        (None, 269..=272 | 285 | 305 | 306 | 315 | 316 | 333 | 337 | 33432) => (ASCII, 1),
        (None, 282 | 283 | 286 | 287 | 45570 | 45571 | 45574 | 50780) => (RATIONAL, 1),
        (None, 318) => (RATIONAL, 2),
        (None, 319 | 532) => (RATIONAL, 6),
        (None, 529) => (RATIONAL, 3),
        (None, 340 | 341) => (DOUBLE, 0),
        (None, 347 | 33723 | 34675 | 36864 | 37724 | 40960 | 41730) => (UNDEFINED, 1),
        (None, 45056 | 45058 | 50839) => (UNDEFINED, 1),
        (None, 45059) => (UNDEFINED, 0),
        (None, 700 | 34377) => (BYTE, 0),
        (None, 45573 | 45575..=45581) => (SIGNED_RATIONAL, 1),
        (Some(EXIF), 36864 | 40960 | 41730) => (UNDEFINED, 1),
        (Some(EXIF), 40965) => (LONG, 1),
        (Some(GPS), 0) => (BYTE, 4),
        (Some(GPS), 5) => (BYTE, 1),
        (Some(GPS), 1 | 3 | 9 | 10 | 12 | 14 | 16 | 19 | 21 | 23 | 25) => (ASCII, 2),
        (Some(GPS), 8 | 18) => (ASCII, 0),
        (Some(GPS), 29) => (ASCII, 11),
        (Some(GPS), 2 | 4 | 7 | 20 | 22) => (RATIONAL, 3),
        (Some(GPS), 6 | 11 | 13 | 15 | 17 | 24 | 26 | 31) => (RATIONAL, 1),
        (Some(GPS), 27 | 28) => (UNDEFINED, 0),
        (Some(GPS), 30) => (SHORT, 1),
        (Some(INTEROP), 1) => (ASCII, 1),
        (Some(INTEROP), 2) => (UNDEFINED, 1),
        _ => return (None, None),
    };
    (Some(kind), Some(length))
}

/// Some tags have names for their values, which Pillow also takes as text.
fn name_of_a_value(tag: u16, group: Option<u16>, text: &[u8]) -> Option<i128> {
    if group.is_some() {
        return None;
    }
    Some(match (tag, text) {
        (259, b"Uncompressed") => 1,
        (259, b"CCITT 1d") => 2,
        (259, b"Group 3 Fax") => 3,
        (259, b"Group 4 Fax") => 4,
        (259, b"LZW") => 5,
        (259, b"JPEG") => 6,
        (259, b"PackBits") => 32773,
        (PHOTOMETRIC, b"WhiteIsZero") => 0,
        (PHOTOMETRIC, b"BlackIsZero") => 1,
        (PHOTOMETRIC, b"RGB") => 2,
        (PHOTOMETRIC, b"RGB Palette") => 3,
        (PHOTOMETRIC, b"Transparency Mask") => 4,
        (PHOTOMETRIC, b"CMYK") => 5,
        (PHOTOMETRIC, b"YCbCr") => 6,
        (PHOTOMETRIC, b"CieLAB") => 8,
        (PHOTOMETRIC, b"CFA") => 32803,
        (PHOTOMETRIC, b"LinearRaw") => 32892,
        (284, b"Contiguous") => 1,
        (284, b"Separate") => 2,
        (296, b"none") => 1,
        (296, b"inch") => 2,
        (296, b"cm") => 3,
        (317, b"none") => 1,
        (317, b"Horizontal Differencing") => 2,
        (50741, b"Unsafe") => 0,
        (50741, b"Safe") => 1,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Big-endian tags with values of up to four bytes.
    fn block(tags: &[(u16, u16, u32, [u8; 4])]) -> Notes {
        let mut out = b"Exif\0\0MM\0*\0\0\0\x08".to_vec();
        out.extend((tags.len() as u16).to_be_bytes());
        for (tag, kind, count, value) in tags {
            out.extend(tag.to_be_bytes());
            out.extend(kind.to_be_bytes());
            out.extend(count.to_be_bytes());
            out.extend(value);
        }
        out.extend([0; 4]);
        Notes {
            exif: Some(out),
            ..Notes::default()
        }
    }

    const SIX: (u16, u16, u32, [u8; 4]) = (274, 3, 1, [0, 6, 0, 0]);

    #[test]
    fn the_orientation_decides() {
        assert_eq!(block(&[SIX]).turn(), Some(Turn::Rotate270));
        assert_eq!(block(&[(274, 3, 1, [0, 1, 0, 0])]).turn(), None);
        assert_eq!(block(&[(274, 1, 1, [6, 0, 0, 0])]).turn(), None, "bytes");
        assert_eq!(block(&[]).turn(), None);
        assert_eq!(Notes::default().turn(), None);
    }

    #[test]
    fn a_tag_that_cannot_be_written_keeps_the_photo_as_it_is() {
        // The width of an image may be any LONG, its fill order not.
        let long = [0, 1, 0, 0];
        assert!(block(&[(256, 4, 1, long), SIX]).turn().is_some());
        assert!(block(&[(266, 4, 1, long), SIX]).turn().is_none());
        // Text where a number belongs, but not if it names one.
        assert!(block(&[(266, 2, 3, *b"cm\0\0"), SIX]).turn().is_none());
        assert!(block(&[SIX, (296, 2, 3, *b"cm\0\0")]).turn().is_some());
    }

    #[test]
    fn xmp_counts_without_exif() {
        let xmp = |text: &[u8]| Notes {
            xmp: Some(Xmp::Bytes(text.to_vec())),
            ..Notes::default()
        };
        assert_eq!(
            xmp(b"a tiff:Orientation=\"8\"").turn(),
            Some(Turn::Rotate90)
        );
        assert_eq!(xmp(b"tiff:Orientation>3<").turn(), Some(Turn::Rotate180));
        assert_eq!(xmp(b"tiff:Orientation='3'").turn(), None);
        let mut both = block(&[(274, 3, 1, [0, 1, 0, 0])]);
        both.xmp = xmp(b"tiff:Orientation>3<").xmp;
        assert_eq!(both.turn(), None);
    }

    #[test]
    fn raw_profiles_are_hex_digits() {
        let read = |text: &str| raw_profile(text).ok();
        assert_eq!(read("\nexif\n 4\n4d 4D\n00"), Some(b"MM\0".to_vec()));
        assert_eq!(read("\nexif\n 4\nabc"), None);
        assert_eq!(read("\nexif\n 4\na bc"), None);
        assert_eq!(read("exif"), Some(Vec::new()));
    }
}

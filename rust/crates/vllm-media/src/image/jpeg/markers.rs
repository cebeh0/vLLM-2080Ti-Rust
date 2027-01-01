// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The markers of a JPEG file and the bytes between them, handed over in
//! parts as Pillow does it. Follows `jdmarker.c`, `jdatasrc.c` and
//! `JpegDecode.c` of Pillow 13.0.0 (MIT-CMU license, Jeffrey A. Clark and
//! contributors) and
//! libjpeg-turbo 3.2.0 (IJG license and BSD-3-Clause; Thomas G. Lane, Guido
//! Vollbeding, D. R. Commander and others).

use super::super::BLOCK;
use super::huffman::Table;

/// Why the decoder stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stop {
    /// It needs the next part of the file.
    Suspended,
    /// `error_exit`
    Broken,
    /// Lossless JPEG, which this port does not decode.
    Lossless,
}

pub(super) type Step<T> = Result<T, Stop>;

/// Where the coefficients of a block belong, in the order of the file; the
/// last 16 are for broken files that go too far.
pub(super) const NATURAL_ORDER: [u8; 80] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63,
];

const SOF0: u8 = 0xc0;
const RST0: u8 = 0xd0;
const RST7: u8 = 0xd7;

/// The part of the file that has been handed over.
#[derive(Debug)]
pub(super) struct Source<'a> {
    pub(super) data: &'a [u8],
    /// What has been used.
    pub(super) pos: usize,
    /// What has been handed over.
    pub(super) end: usize,
    /// Bytes to leave out of the parts that follow.
    skip: usize,
    /// A marker that has been read but not handled; 0: none.
    pub(super) marker: u8,
    next_restart: u8,
}

impl<'a> Source<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            end: 0,
            skip: 0,
            marker: 0,
            next_restart: 0,
        }
    }

    /// Hands over the next part with something to use in it; `false` at the
    /// end of the file.
    pub(super) fn feed(&mut self) -> bool {
        loop {
            let end = self.data.len().min(self.end + BLOCK);
            if end == self.end {
                return false;
            }
            self.end = end;
            self.skip(self.skip);
            if self.skip == 0 {
                return true;
            }
        }
    }

    pub(super) fn left(&self) -> usize {
        self.end - self.pos
    }

    /// `skip_input_data`
    fn skip(&mut self, count: usize) {
        let now = count.min(self.left());
        self.pos += now;
        self.skip = count - now;
    }

    pub(super) fn byte_at(&self, at: usize) -> Step<u8> {
        if at < self.end {
            Ok(self.data[at])
        } else {
            Err(Stop::Suspended)
        }
    }

    /// `next_marker`: junk in front of the marker is left out.
    fn next_marker(&mut self) -> Step<()> {
        loop {
            while self.byte_at(self.pos)? != 0xff {
                self.pos += 1;
            }
            let mut at = self.pos + 1;
            while self.byte_at(at)? == 0xff {
                at += 1;
            }
            self.pos = at + 1;
            if self.data[at] != 0 {
                self.marker = self.data[at];
                return Ok(());
            }
        }
    }

    /// `read_restart_marker`
    pub(super) fn read_restart(&mut self) -> Step<()> {
        if self.marker == 0 {
            self.next_marker()?;
        }
        if self.marker == RST0 + self.next_restart {
            self.marker = 0;
        } else {
            self.resync()?;
        }
        self.next_restart = (self.next_restart + 1) & 7;
        Ok(())
    }

    /// `jpeg_resync_to_restart`
    fn resync(&mut self) -> Step<()> {
        loop {
            let ahead = match self.marker {
                RST0..=RST7 => (self.marker - RST0).wrapping_sub(self.next_restart) & 7,
                SOF0.. => return Ok(()),
                _ => 7,
            };
            match ahead {
                1 | 2 => return Ok(()),
                6 | 7 => self.next_marker()?,
                _ => {
                    self.marker = 0;
                    return Ok(());
                }
            }
        }
    }
}

/// The bytes after a marker; they count as used once all of them are there.
struct Parameters<'s, 'a> {
    source: &'s mut Source<'a>,
    at: usize,
}

impl Parameters<'_, '_> {
    fn byte(&mut self) -> Step<u8> {
        let byte = self.source.byte_at(self.at)?;
        self.at += 1;
        Ok(byte)
    }

    fn word(&mut self) -> Step<u16> {
        Ok(u16::from_be_bytes([self.byte()?, self.byte()?]))
    }

    fn done(self) {
        self.source.pos = self.at;
    }
}

#[derive(Debug)]
pub(super) struct Component {
    pub(super) id: u8,
    /// Sampling factors.
    pub(super) h: usize,
    pub(super) v: usize,
    pub(super) quant_table: u8,
    pub(super) dc_table: u8,
    pub(super) ac_table: u8,
}

/// `SOFn`
#[derive(Debug)]
pub(super) struct Frame {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) components: Vec<Component>,
    pub(super) progressive: bool,
    pub(super) arithmetic: bool,
    pub(super) lossless: bool,
}

impl Frame {
    /// The largest sampling factors.
    pub(super) fn largest(&self) -> (usize, usize) {
        let largest = |of: fn(&Component) -> usize| self.components.iter().map(of).max();
        (largest(|c| c.h).unwrap_or(1), largest(|c| c.v).unwrap_or(1))
    }
}

/// `SOS`
#[derive(Clone, Debug, Default)]
pub(super) struct Selection {
    /// Which components, in the order of the scan.
    pub(super) components: Vec<usize>,
    /// `Ss`, `Se`, `Ah` and `Al`
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) high: u32,
    pub(super) low: u32,
}

/// What [`Markers::read`] ends with.
#[derive(Debug)]
pub(super) enum Reached {
    Scan(Selection),
    End,
}

/// Everything the markers have set so far.
#[derive(Debug)]
pub(super) struct Markers {
    pub(super) quant: [Option<Box<[u16; 64]>>; 4],
    pub(super) dc: [Option<Box<Table>>; 4],
    pub(super) ac: [Option<Box<Table>>; 4],
    pub(super) restart_interval: u32,
    /// Conditioning of the arithmetic coder: `L` and `U` of each DC table and
    /// `Kx` of each AC table.
    pub(super) dc_range: [(u8, u8); 16],
    pub(super) ac_split: [u8; 16],
    pub(super) jfif: bool,
    pub(super) adobe: Option<u8>,
    pub(super) frame: Option<Frame>,
    started: bool,
}

impl Markers {
    pub(super) fn new() -> Self {
        Self {
            quant: Default::default(),
            dc: Default::default(),
            ac: Default::default(),
            restart_interval: 0,
            dc_range: [(0, 1); 16],
            ac_split: [5; 16],
            jfif: false,
            adobe: None,
            frame: None,
            started: false,
        }
    }

    /// Ready for the next picture; the tables stay.
    pub(super) fn restart(&mut self) {
        self.started = false;
        self.frame = None;
    }

    /// `read_markers`
    pub(super) fn read(&mut self, source: &mut Source) -> Step<Reached> {
        loop {
            if source.marker == 0 {
                if self.started {
                    source.next_marker()?;
                } else {
                    // Nothing may come before the first one.
                    if [source.byte_at(source.pos)?, source.byte_at(source.pos + 1)?]
                        != [0xff, 0xd8]
                    {
                        return Err(Stop::Broken);
                    }
                    source.pos += 2;
                    source.marker = 0xd8;
                }
            }
            let marker = source.marker;
            let mut p = Parameters {
                at: source.pos,
                source,
            };
            match marker {
                0xd8 => {
                    if self.started {
                        return Err(Stop::Broken);
                    }
                    self.started = true;
                    self.dc_range = [(0, 1); 16];
                    self.ac_split = [5; 16];
                    self.restart_interval = 0;
                    self.jfif = false;
                    self.adobe = None;
                }
                0xc0..=0xc3 | 0xc9..=0xcb => {
                    self.frame(marker, &mut p)?;
                    p.done();
                }
                0xda => {
                    let selection = self.scan(&mut p)?;
                    p.done();
                    source.marker = 0;
                    source.next_restart = 0;
                    return Ok(Reached::Scan(selection));
                }
                0xd9 => {
                    source.marker = 0;
                    return Ok(Reached::End);
                }
                0xc4 => {
                    self.huffman_tables(&mut p)?;
                    p.done();
                }
                0xcc => {
                    self.conditioning(&mut p)?;
                    p.done();
                }
                0xdb => {
                    self.quantization(&mut p)?;
                    p.done();
                }
                0xdd => {
                    if p.word()? != 4 {
                        return Err(Stop::Broken);
                    }
                    self.restart_interval = p.word()?.into();
                    p.done();
                }
                0xe0..=0xef | 0xfe | 0xdc => {
                    let mut left = usize::from(p.word()?).saturating_sub(2);
                    if matches!(marker, 0xe0 | 0xee) {
                        let mut start = Vec::with_capacity(14);
                        for _ in 0..left.min(14) {
                            start.push(p.byte()?);
                        }
                        left -= start.len();
                        if marker == 0xe0 && start.len() == 14 && start.starts_with(b"JFIF\0") {
                            self.jfif = true;
                        }
                        if marker == 0xee && start.len() >= 12 && start.starts_with(b"Adobe") {
                            self.adobe = Some(start[11]);
                        }
                    }
                    p.done();
                    source.skip(left);
                }
                0x01 | RST0..=RST7 => {}
                _ => return Err(Stop::Broken),
            }
            source.marker = 0;
        }
    }

    /// `get_sof`
    fn frame(&mut self, marker: u8, p: &mut Parameters) -> Step<()> {
        if self.frame.is_some() {
            return Err(Stop::Broken);
        }
        let length = usize::from(p.word()?);
        let _precision = p.byte()?;
        let (height, width) = (p.word()?.into(), p.word()?.into());
        let count = usize::from(p.byte()?);
        if width == 0 || height == 0 || count == 0 || length != 8 + 3 * count {
            return Err(Stop::Broken);
        }
        let mut components = Vec::with_capacity(count);
        for _ in 0..count {
            let (id, factors, quant_table) = (p.byte()?, p.byte()?, p.byte()?);
            components.push(Component {
                id,
                h: usize::from(factors >> 4),
                v: usize::from(factors & 15),
                quant_table,
                dc_table: 0,
                ac_table: 0,
            });
        }
        self.frame = Some(Frame {
            width,
            height,
            components,
            progressive: matches!(marker, 0xc2 | 0xca),
            arithmetic: marker >= 0xc9,
            lossless: matches!(marker, 0xc3 | 0xcb),
        });
        Ok(())
    }

    /// `get_sos`
    fn scan(&mut self, p: &mut Parameters) -> Step<Selection> {
        let frame = self.frame.as_mut().ok_or(Stop::Broken)?;
        let length = usize::from(p.word()?);
        let count = usize::from(p.byte()?);
        if length != 2 * count + 6 || !(1..=4).contains(&count) {
            return Err(Stop::Broken);
        }
        let mut selected: Vec<usize> = Vec::with_capacity(count);
        for _ in 0..count {
            let (id, tables) = (p.byte()?, p.byte()?);
            // Components may share an id: with each place of the scan that is
            // filled, the component of the same number is out.
            let mut known = frame.components.iter_mut().enumerate().take(4);
            let (at, component) = known
                .find(|(at, c)| *at >= selected.len() && c.id == id)
                .ok_or(Stop::Broken)?;
            component.dc_table = tables >> 4;
            component.ac_table = tables & 15;
            if selected.contains(&at) {
                return Err(Stop::Broken);
            }
            selected.push(at);
        }
        let (start, end, bits) = (p.byte()?, p.byte()?, p.byte()?);
        Ok(Selection {
            components: selected,
            start: start.into(),
            end: end.into(),
            high: u32::from(bits >> 4),
            low: u32::from(bits & 15),
        })
    }

    /// `get_dht`
    fn huffman_tables(&mut self, p: &mut Parameters) -> Step<()> {
        let mut left = i32::from(p.word()?) - 2;
        while left > 16 {
            let index = p.byte()?;
            let mut table = Box::new(Table::default());
            for bits in &mut table.bits[1..] {
                *bits = p.byte()?;
            }
            let count: i32 = table.bits.iter().map(|&n| i32::from(n)).sum();
            left -= 17;
            if count > 256 || count > left {
                return Err(Stop::Broken);
            }
            for value in &mut table.values[..count as usize] {
                *value = p.byte()?;
            }
            left -= count;
            let (tables, index) = match index & 0x10 {
                0 => (&mut self.dc, index),
                _ => (&mut self.ac, index - 0x10),
            };
            *tables.get_mut(usize::from(index)).ok_or(Stop::Broken)? = Some(table);
        }
        if left != 0 {
            return Err(Stop::Broken);
        }
        Ok(())
    }

    /// `get_dac`
    fn conditioning(&mut self, p: &mut Parameters) -> Step<()> {
        let mut left = i32::from(p.word()?) - 2;
        while left > 0 {
            let (index, value) = (usize::from(p.byte()?), p.byte()?);
            left -= 2;
            match index {
                0..=15 => {
                    self.dc_range[index] = (value & 15, value >> 4);
                    if value & 15 > value >> 4 {
                        return Err(Stop::Broken);
                    }
                }
                16..=31 => self.ac_split[index - 16] = value,
                _ => return Err(Stop::Broken),
            }
        }
        if left != 0 {
            return Err(Stop::Broken);
        }
        Ok(())
    }

    /// `get_dqt`
    fn quantization(&mut self, p: &mut Parameters) -> Step<()> {
        let mut left = i32::from(p.word()?) - 2;
        while left > 0 {
            let kind = p.byte()?;
            let wide = kind >> 4 != 0;
            let table = self.quant.get_mut(usize::from(kind & 15));
            let table = table
                .ok_or(Stop::Broken)?
                .get_or_insert_with(|| Box::new([0; 64]));
            for &at in &NATURAL_ORDER[..64] {
                table[usize::from(at)] = if wide { p.word()? } else { p.byte()?.into() };
            }
            left -= if wide { 129 } else { 65 };
        }
        if left != 0 {
            return Err(Stop::Broken);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(data: &[u8]) -> Source<'_> {
        let mut source = Source::new(data);
        source.feed();
        source
    }

    #[test]
    fn restarts_find_their_place_again() {
        let restart = |data: &[u8], next: u8| {
            let mut source = source(data);
            source.next_restart = next;
            let done = source.read_restart();
            (done, source.marker, source.pos, source.next_restart)
        };
        // The one expected, with junk in front of it.
        assert_eq!(restart(b"ab\xff\xff\xd3", 3), (Ok(()), 0, 5, 4));
        // One or two are missing: they are taken for empty.
        assert_eq!(restart(b"\xff\xd4", 3), (Ok(()), 0xd4, 2, 4));
        assert_eq!(restart(b"\xff\xd1", 7), (Ok(()), 0xd1, 2, 0));
        // One of the past is left out.
        assert_eq!(restart(b"\xff\xd2\xff\xd3", 3), (Ok(()), 0, 4, 4));
        assert_eq!(restart(b"\xff\xd2\xff\xd4", 3), (Ok(()), 0xd4, 4, 4));
        // Too far away to tell.
        assert_eq!(restart(b"\xff\xd6", 3), (Ok(()), 0, 2, 4));
        assert_eq!(restart(b"\xff\xd9", 3), (Ok(()), 0xd9, 2, 4));
        assert_eq!(restart(b"\xff\x02\xff", 3).0, Err(Stop::Suspended));
    }

    /// libjpeg-turbo refuses it at once, also if the file ends there.
    #[test]
    fn a_second_frame_is_an_error() {
        let frame = b"\xff\xd8\xff\xc0\0\x0b\x08\0\x01\0\x01\x01\x01\x11\0";
        for (rest, stop) in [
            (&b""[..], Stop::Suspended),
            (b"\xff", Stop::Suspended),
            (b"\xff\xc0", Stop::Broken),
            (b"\xff\xc9", Stop::Broken),
            (b"\xff\xc4", Stop::Suspended),
        ] {
            let data = [frame, rest].concat();
            let read = Markers::new().read(&mut source(&data));
            assert_eq!(read.unwrap_err(), stop, "{rest:x?}");
        }
    }

    #[test]
    fn skipped_bytes_may_be_in_the_next_part() {
        let data = vec![0; 2 * BLOCK + 5];
        let mut source = source(&data);
        assert_eq!(source.left(), BLOCK);
        source.skip(2 * BLOCK + 3);
        assert_eq!(source.left(), 0);
        assert!(source.feed());
        assert_eq!((source.pos, source.left()), (2 * BLOCK + 3, 2));
        assert!(!source.feed());
    }
}

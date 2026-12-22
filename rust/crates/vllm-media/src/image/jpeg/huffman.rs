// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Huffman coding in JPEG files. Follows `jdhuff.c`, `jdhuff.h`,
//! `jdphuff.c` and `jstdhuff.c` of libjpeg-turbo 3.2.0 (IJG license and
//! BSD-3-Clause; Thomas G. Lane, D. R. Commander and others).
//!
//! How far the decoder reads ahead is part of an error message, so it fills
//! its bit buffer at the same places as libjpeg-turbo.

use super::markers::{Markers, Source, Step, Stop, NATURAL_ORDER};
use super::scan::Scan;

/// `HUFF_LOOKAHEAD`
const LOOKAHEAD: u32 = 8;
/// `MIN_GET_BITS`
const FILLED: u32 = 57;

/// How many codes of each length there are, and what they stand for.
#[derive(Clone, Debug)]
pub(super) struct Table {
    pub(super) bits: [u8; 17],
    pub(super) values: [u8; 256],
}

impl Default for Table {
    fn default() -> Self {
        Self {
            bits: [0; 17],
            values: [0; 256],
        }
    }
}

impl Table {
    /// `std_huff_tables`: Motion JPEG leaves these out.
    pub(super) fn standard(ac: bool, chroma: bool) -> Self {
        #[rustfmt::skip]
        const DC: [[u8; 16]; 2] = [
            [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        ];
        #[rustfmt::skip]
        const AC: [[u8; 16]; 2] = [
            [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125],
            [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119],
        ];
        #[rustfmt::skip]
        const AC_VALUES: [[u8; 162]; 2] = [
            [
                0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51,
                0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1,
                0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18,
                0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
                0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57,
                0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75,
                0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92,
                0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
                0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
                0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8,
                0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2,
                0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
            ],
            [
                0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07,
                0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09,
                0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25,
                0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
                0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56,
                0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74,
                0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
                0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
                0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba,
                0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6,
                0xd7, 0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2,
                0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
            ],
        ];
        let mut table = Self::default();
        let chroma = usize::from(chroma);
        let bits = if ac { &AC } else { &DC };
        table.bits[1..].copy_from_slice(&bits[chroma]);
        if ac {
            table.values[..162].copy_from_slice(&AC_VALUES[chroma]);
        } else {
            for (i, value) in table.values[..12].iter_mut().enumerate() {
                *value = i as u8;
            }
        }
        table
    }
}

/// `d_derived_tbl`
#[derive(Debug)]
struct Codes {
    /// For the next 8 bits: the length of the code in them and its value; the
    /// length is 9 if the code is longer.
    lookup: [u16; 1 << LOOKAHEAD],
    max: [i32; 18],
    offset: [i32; 18],
    values: [u8; 256],
}

impl Codes {
    /// `jpeg_make_d_derived_tbl`
    fn new(tables: &[Option<Box<Table>>; 4], index: u8, dc: bool) -> Step<Box<Self>> {
        let table = tables.get(usize::from(index)).and_then(Option::as_ref);
        let table = table.ok_or(Stop::Broken)?;
        let mut codes = Box::new(Self {
            lookup: [(LOOKAHEAD as u16 + 1) << LOOKAHEAD; 1 << LOOKAHEAD],
            max: [-1; 18],
            offset: [0; 18],
            values: table.values,
        });
        codes.max[17] = 0xf_ffff;
        // `first`: the index of the first value of a length
        let (mut code, mut first) = (0i32, 0usize);
        for length in 1..=16u32 {
            let count = usize::from(table.bits[length as usize]);
            if first + count > 256 {
                return Err(Stop::Broken);
            }
            if count > 0 {
                codes.offset[length as usize] = first as i32 - code;
                codes.max[length as usize] = code + count as i32 - 1;
            }
            // No code may be all ones.
            if code + count as i32 >= 1 << length {
                return Err(Stop::Broken);
            }
            if length <= LOOKAHEAD {
                let span = 1 << (LOOKAHEAD - length);
                for i in 0..count {
                    let at = (code as usize + i) * span;
                    let entry = (length as u16) << LOOKAHEAD | u16::from(table.values[first + i]);
                    codes.lookup[at..at + span].fill(entry);
                }
            }
            code = (code + count as i32) << 1;
            first += count;
        }
        if dc && table.values[..first].iter().any(|&value| value > 15) {
            return Err(Stop::Broken);
        }
        Ok(codes)
    }
}

/// `HUFF_EXTEND`
fn extend(value: i32, bits: u32) -> i32 {
    if value < 1 << (bits - 1) {
        value - (1 << bits) + 1
    } else {
        value
    }
}

/// The next bits of the file.
struct Reader<'r, 'a> {
    source: &'r mut Source<'a>,
    insufficient: &'r mut bool,
    hold: u64,
    held: u32,
    at: usize,
}

impl Reader<'_, '_> {
    /// `jpeg_fill_bit_buffer`: after a marker there are only zeros.
    fn fill(&mut self, bits: u32) -> Step<()> {
        while self.source.marker == 0 {
            if self.held >= FILLED {
                return Ok(());
            }
            let mut byte = self.source.byte_at(self.at)?;
            self.at += 1;
            if byte == 0xff {
                while byte == 0xff {
                    byte = self.source.byte_at(self.at)?;
                    self.at += 1;
                }
                if byte != 0 {
                    self.source.marker = byte;
                    break;
                }
                byte = 0xff;
            }
            self.hold = self.hold << 8 | u64::from(byte);
            self.held += 8;
        }
        if bits > self.held {
            *self.insufficient = true;
            self.hold <<= FILLED - self.held;
            self.held = FILLED;
        }
        Ok(())
    }

    /// `FILL_BIT_BUFFER_FAST`: does not look for the end of the data.
    fn fill_fast(&mut self) {
        if self.held > 16 {
            return;
        }
        for _ in 0..6 {
            let get = |at: usize| self.source.data.get(at).copied().unwrap_or(0);
            let mut byte = get(self.at);
            self.at += 1;
            if byte == 0xff {
                let next = get(self.at);
                self.at += 1;
                if next != 0 {
                    self.source.marker = next;
                    self.at -= 2;
                    byte = 0;
                }
            }
            self.hold = self.hold << 8 | u64::from(byte);
            self.held += 8;
        }
    }

    /// Makes sure that there are so many bits.
    fn need<const FAST: bool>(&mut self, bits: u32) -> Step<()> {
        if FAST {
            self.fill_fast();
        } else if self.held < bits {
            self.fill(bits)?;
        }
        Ok(())
    }

    fn take(&mut self, bits: u32) -> i32 {
        self.held -= bits;
        (self.hold >> self.held) as i32 & ((1 << bits) - 1)
    }

    /// A number of so many bits.
    fn bits<const FAST: bool>(&mut self, bits: u32) -> Step<i32> {
        self.need::<FAST>(bits)?;
        Ok(self.take(bits))
    }

    fn bit(&mut self) -> Step<bool> {
        Ok(self.bits::<false>(1)? != 0)
    }

    /// `HUFF_DECODE` and `HUFF_DECODE_FAST`
    fn symbol<const FAST: bool>(&mut self, codes: &Codes) -> Step<u8> {
        if FAST {
            self.fill_fast();
        } else if self.held < LOOKAHEAD {
            self.fill(0)?;
            if self.held < LOOKAHEAD {
                return self.long_symbol::<FAST>(codes, 1);
            }
        }
        let look = (self.hold >> (self.held - LOOKAHEAD)) as usize & ((1 << LOOKAHEAD) - 1);
        let entry = codes.lookup[look];
        let length = u32::from(entry >> LOOKAHEAD);
        if length > LOOKAHEAD {
            return self.long_symbol::<FAST>(codes, length);
        }
        self.held -= length;
        Ok(entry as u8)
    }

    /// `jpeg_huff_decode`, for codes of at least `length` bits
    fn long_symbol<const FAST: bool>(&mut self, codes: &Codes, mut length: u32) -> Step<u8> {
        if !FAST {
            self.need::<FAST>(length)?;
        }
        let mut code = self.take(length);
        while code > codes.max[length as usize] {
            if !FAST {
                self.need::<FAST>(1)?;
            }
            code = code << 1 | self.take(1);
            length += 1;
        }
        if length > 16 {
            return Ok(0);
        }
        let at = code + codes.offset[length as usize];
        Ok(codes.values[(at & 0xff) as usize])
    }

    /// A number whose size comes first.
    fn signed<const FAST: bool>(&mut self, size: u32) -> Step<i32> {
        if size == 0 {
            return Ok(0);
        }
        Ok(extend(self.bits::<FAST>(size)?, size))
    }
}

/// `huff_entropy_decoder` and `phuff_entropy_decoder`
#[derive(Debug)]
pub(super) struct Huffman {
    dc: [Option<Box<Codes>>; 4],
    ac: [Option<Box<Codes>>; 4],
    hold: u64,
    held: u32,
    /// The data ended too early; the rest stays as it is.
    pub(super) insufficient: bool,
    last_dc: [i32; 4],
    /// Blocks that have ended already.
    ended: u32,
    restarts_to_go: u32,
}

impl Huffman {
    /// `start_pass`
    pub(super) fn new(scan: &Scan, markers: &Markers) -> Step<Self> {
        let (mut dc, mut ac): ([_; 4], [_; 4]) = Default::default();
        let uses_dc = !scan.progressive || (scan.start == 0 && scan.high == 0);
        let uses_ac = !scan.progressive || scan.start > 0;
        for slot in &scan.slots {
            if uses_dc {
                let codes = Codes::new(&markers.dc, slot.dc_table, true)?;
                dc[usize::from(slot.dc_table)] = Some(codes);
            }
            if uses_ac {
                let codes = Codes::new(&markers.ac, slot.ac_table, false)?;
                ac[usize::from(slot.ac_table)] = Some(codes);
            }
        }
        Ok(Self {
            dc,
            ac,
            hold: 0,
            held: 0,
            insufficient: false,
            last_dc: [0; 4],
            ended: 0,
            restarts_to_go: scan.restart_interval,
        })
    }

    /// `decode_mcu`: the blocks that belong together. When it is suspended,
    /// it starts again with the same blocks.
    pub(super) fn decode(
        &mut self,
        source: &mut Source,
        scan: &Scan,
        blocks: &mut [[i16; 64]],
    ) -> Step<()> {
        if scan.restart_interval > 0 && self.restarts_to_go == 0 {
            self.held = 0;
            source.read_restart()?;
            self.last_dc = [0; 4];
            self.ended = 0;
            self.restarts_to_go = scan.restart_interval;
            if source.marker == 0 {
                self.insufficient = false;
            }
        }
        match (scan.progressive, scan.start, scan.high) {
            (true, 0, 1..) => self.dc_refine(source, scan, blocks)?,
            _ if self.insufficient => {}
            (false, ..) => {
                // As long as there is enough data for any block, nothing is
                // checked; at a marker the block is decoded again.
                let fast = scan.restart_interval == 0
                    && source.marker == 0
                    && source.left() >= 512 * blocks.len();
                if !(fast && self.sequential::<true>(source, scan, blocks)?) {
                    self.sequential::<false>(source, scan, blocks)?;
                }
            }
            (true, 0, 0) => self.dc_first(source, scan, blocks)?,
            (true, _, 0) => self.ac_first(source, scan, &mut blocks[0])?,
            (true, ..) => self.ac_refine(source, scan, &mut blocks[0])?,
        }
        self.restarts_to_go = self.restarts_to_go.wrapping_sub(1);
        Ok(())
    }

    fn dc_codes(&self, table: u8) -> Step<&Codes> {
        self.dc[usize::from(table)].as_deref().ok_or(Stop::Broken)
    }

    fn ac_codes(&self, table: u8) -> Step<&Codes> {
        self.ac[usize::from(table)].as_deref().ok_or(Stop::Broken)
    }

    /// `decode_mcu_slow` and `decode_mcu_fast`; `false` if there was a marker
    /// on the fast way.
    fn sequential<const FAST: bool>(
        &mut self,
        source: &mut Source,
        scan: &Scan,
        blocks: &mut [[i16; 64]],
    ) -> Step<bool> {
        let mut last_dc = self.last_dc;
        let mut insufficient = self.insufficient;
        let mut reader = Reader {
            at: source.pos,
            source,
            insufficient: &mut insufficient,
            hold: self.hold,
            held: self.held,
        };
        for (slot, block) in scan.slots.iter().zip(blocks) {
            let (dc, ac) = (self.dc_codes(slot.dc_table)?, self.ac_codes(slot.ac_table)?);
            let size = reader.symbol::<FAST>(dc)?;
            let last = &mut last_dc[slot.component];
            *last = last.wrapping_add(reader.signed::<FAST>(size.into())?);
            block[0] = *last as i16;
            let mut k = 1;
            while k < 64 {
                let symbol = reader.symbol::<FAST>(ac)?;
                let (run, size) = (usize::from(symbol >> 4), u32::from(symbol & 15));
                k += run;
                if size > 0 {
                    let value = reader.signed::<FAST>(size)?;
                    block[usize::from(NATURAL_ORDER[k])] = value as i16;
                } else if run != 15 {
                    break;
                }
                k += 1;
            }
        }
        if FAST && reader.source.marker != 0 {
            reader.source.marker = 0;
            return Ok(false);
        }
        reader.source.pos = reader.at;
        (self.hold, self.held) = (reader.hold, reader.held);
        self.insufficient = insufficient;
        self.last_dc = last_dc;
        Ok(true)
    }

    /// `decode_mcu_DC_first`
    fn dc_first(&mut self, source: &mut Source, scan: &Scan, blocks: &mut [[i16; 64]]) -> Step<()> {
        let mut last_dc = self.last_dc;
        let mut insufficient = self.insufficient;
        let mut reader = Reader {
            at: source.pos,
            source,
            insufficient: &mut insufficient,
            hold: self.hold,
            held: self.held,
        };
        for (slot, block) in scan.slots.iter().zip(blocks) {
            let size = reader.symbol::<false>(self.dc_codes(slot.dc_table)?)?;
            let difference = reader.signed::<false>(size.into())?;
            let last = &mut last_dc[slot.component];
            *last = last.checked_add(difference).ok_or(Stop::Broken)?;
            block[0] = (*last << scan.low) as i16;
        }
        reader.source.pos = reader.at;
        (self.hold, self.held) = (reader.hold, reader.held);
        self.insufficient = insufficient;
        self.last_dc = last_dc;
        Ok(())
    }

    /// `decode_mcu_AC_first`
    fn ac_first(&mut self, source: &mut Source, scan: &Scan, block: &mut [i16; 64]) -> Step<()> {
        if self.ended > 0 {
            self.ended -= 1;
            return Ok(());
        }
        let mut insufficient = self.insufficient;
        let mut ended = 0;
        let mut reader = Reader {
            at: source.pos,
            source,
            insufficient: &mut insufficient,
            hold: self.hold,
            held: self.held,
        };
        let codes = self.ac_codes(scan.slots[0].ac_table)?;
        let mut k = scan.start;
        while k <= scan.end {
            let symbol = reader.symbol::<false>(codes)?;
            let (run, size) = (u32::from(symbol >> 4), u32::from(symbol & 15));
            if size > 0 {
                k += run as usize;
                let value = reader.signed::<false>(size)? << scan.low;
                block[usize::from(NATURAL_ORDER[k])] = value as i16;
            } else if run == 15 {
                k += 15;
            } else {
                ended = 1 << run;
                if run > 0 {
                    ended += reader.bits::<false>(run)? as u32;
                }
                ended -= 1;
                break;
            }
            k += 1;
        }
        reader.source.pos = reader.at;
        (self.hold, self.held) = (reader.hold, reader.held);
        self.insufficient = insufficient;
        self.ended = ended;
        Ok(())
    }

    /// `decode_mcu_DC_refine`
    fn dc_refine(
        &mut self,
        source: &mut Source,
        scan: &Scan,
        blocks: &mut [[i16; 64]],
    ) -> Step<()> {
        let mut insufficient = self.insufficient;
        let mut reader = Reader {
            at: source.pos,
            source,
            insufficient: &mut insufficient,
            hold: self.hold,
            held: self.held,
        };
        for block in blocks {
            if reader.bit()? {
                block[0] |= 1 << scan.low;
            }
        }
        reader.source.pos = reader.at;
        (self.hold, self.held) = (reader.hold, reader.held);
        self.insufficient = insufficient;
        Ok(())
    }

    /// `decode_mcu_AC_refine`. Works on a copy: with the coefficients that
    /// are new, a suspended block could not be started again.
    fn ac_refine(&mut self, source: &mut Source, scan: &Scan, to: &mut [i16; 64]) -> Step<()> {
        let mut block = *to;
        let plus = 1i16 << scan.low;
        let minus = -1i16 << scan.low;
        let mut insufficient = self.insufficient;
        let mut ended = self.ended;
        let mut reader = Reader {
            at: source.pos,
            source,
            insufficient: &mut insufficient,
            hold: self.hold,
            held: self.held,
        };
        let refine = |reader: &mut Reader, value: &mut i16| -> Step<()> {
            if reader.bit()? && *value & plus == 0 {
                *value = value.wrapping_add(if *value >= 0 { plus } else { minus });
            }
            Ok(())
        };
        let mut k = scan.start;
        if ended == 0 {
            let codes = self.ac_codes(scan.slots[0].ac_table)?;
            while k <= scan.end {
                let symbol = reader.symbol::<false>(codes)?;
                let (mut run, size) = (u32::from(symbol >> 4), symbol & 15);
                let mut new = None;
                if size > 0 {
                    new = Some(if reader.bit()? { plus } else { minus });
                } else if run != 15 {
                    ended = 1 << run;
                    if run > 0 {
                        ended += reader.bits::<false>(run)? as u32;
                    }
                    break;
                }
                // Over the coefficients that are known and `run` others.
                while k <= scan.end {
                    let value = &mut block[usize::from(NATURAL_ORDER[k])];
                    if *value != 0 {
                        refine(&mut reader, value)?;
                    } else if run == 0 {
                        break;
                    } else {
                        run -= 1;
                    }
                    k += 1;
                }
                if let Some(new) = new {
                    block[usize::from(NATURAL_ORDER[k])] = new;
                }
                k += 1;
            }
        }
        if ended > 0 {
            while k <= scan.end {
                let value = &mut block[usize::from(NATURAL_ORDER[k])];
                if *value != 0 {
                    refine(&mut reader, value)?;
                }
                k += 1;
            }
            ended -= 1;
        }
        reader.source.pos = reader.at;
        (self.hold, self.held) = (reader.hold, reader.held);
        self.insufficient = insufficient;
        self.ended = ended;
        *to = block;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tables(bits: &[u8], values: &[u8]) -> [Option<Box<Table>>; 4] {
        let mut table = Table::default();
        table.bits[1..=bits.len()].copy_from_slice(bits);
        table.values[..values.len()].copy_from_slice(values);
        [Some(Box::new(table)), None, None, None]
    }

    #[test]
    fn numbers_with_a_sign() {
        assert_eq!([0, 1].map(|v| extend(v, 1)), [-1, 1]);
        assert_eq!([0, 3, 4, 7].map(|v| extend(v, 3)), [-7, -4, 4, 7]);
        assert_eq!(extend(0, 15), -32767);
    }

    #[test]
    fn codes_must_leave_out_the_one_with_only_ones() {
        assert!(Codes::new(&tables(&[1], &[3]), 0, true).is_ok());
        assert!(Codes::new(&tables(&[2], &[3, 4]), 0, true).is_err());
        assert!(Codes::new(&tables(&[1, 1], &[3, 4]), 0, true).is_ok());
        assert!(Codes::new(&tables(&[1, 2], &[3, 4, 5]), 0, true).is_err());
        assert!(Codes::new(&tables(&[1], &[16]), 0, true).is_err());
        assert!(Codes::new(&tables(&[1], &[16]), 0, false).is_ok());
        assert!(Codes::new(&tables(&[1], &[3]), 1, true).is_err());
        assert!(Codes::new(&tables(&[], &[]), 0, true).is_ok());
    }

    #[test]
    fn long_codes_are_found_bit_by_bit() {
        let mut table = Table::standard(true, false);
        table.values[161] = 0x77;
        let codes = Codes::new(&[Some(Box::new(table)), None, None, None], 0, false);
        let codes = codes.unwrap();
        // The last code of 16 bits, one after it, and a marker.
        let data = [0xff, 0x00, 0xfe, 0xff, 0x00, 0xff, 0x00, 0xff, 0xd9];
        let mut source = Source::new(&data);
        source.feed();
        let mut insufficient = false;
        let mut reader = Reader {
            source: &mut source,
            insufficient: &mut insufficient,
            hold: 0,
            held: 0,
            at: 0,
        };
        assert_eq!(reader.symbol::<false>(&codes), Ok(0x77));
        assert_eq!(reader.held, 16);
        assert_eq!(reader.symbol::<false>(&codes), Ok(0));
        assert!(*reader.insufficient);
        assert_eq!(reader.source.marker, 0xd9);
    }
}

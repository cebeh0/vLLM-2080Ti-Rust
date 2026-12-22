// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Arithmetic coding in JPEG files. Follows `jdarith.c` and `jaricom.c` of
//! libjpeg-turbo 3.2.0 (IJG license; Guido Vollbeding).

use super::markers::{Markers, Source, Step, Stop, NATURAL_ORDER};
use super::scan::Scan;

/// `jpeg_aritab`: for each state its probability in the upper half, then the
/// next state after the more probable symbol, then the one after the less
/// probable symbol with bit 7 for a change of sides.
#[rustfmt::skip]
const STATES: [u32; 114] = [
    0x5a1d0181, 0x2586020e, 0x11140310, 0x080b0412, 0x03d80514, 0x01da0617, 0x00e50719, 0x006f081c,
    0x0036091e, 0x001a0a21, 0x000d0b23, 0x00060c09, 0x00030d0a, 0x00010d0c, 0x5a7f0f8f, 0x3f251024,
    0x2cf21126, 0x207c1227, 0x17b91328, 0x1182142a, 0x0cef152b, 0x09a1162d, 0x072f172e, 0x055c1830,
    0x04061931, 0x03031a33, 0x02401b34, 0x01b11c36, 0x01441d38, 0x00f51e39, 0x00b71f3b, 0x008a203c,
    0x0068213e, 0x004e223f, 0x003b2320, 0x002c0921, 0x5ae125a5, 0x484c2640, 0x3a0d2741, 0x2ef12843,
    0x261f2944, 0x1f332a45, 0x19a82b46, 0x15182c48, 0x11772d49, 0x0e742e4a, 0x0bfb2f4b, 0x09f8304d,
    0x0861314e, 0x0706324f, 0x05cd3330, 0x04de3432, 0x040f3532, 0x03633633, 0x02d43734, 0x025c3835,
    0x01f83936, 0x01a43a37, 0x01603b38, 0x01253c39, 0x00f63d3a, 0x00cb3e3b, 0x00ab3f3d, 0x008f203d,
    0x5b1241c1, 0x4d044250, 0x412c4351, 0x37d84452, 0x2fe84553, 0x293c4654, 0x23794756, 0x1edf4857,
    0x1aa94957, 0x174e4a48, 0x14244b48, 0x119c4c4a, 0x0f6b4d4a, 0x0d514e4b, 0x0bb64f4d, 0x0a40304d,
    0x583251d0, 0x4d1c5258, 0x438e5359, 0x3bdd545a, 0x34ee555b, 0x2eae565c, 0x299a575d, 0x25164756,
    0x557059d8, 0x4ca95a5f, 0x44d95b60, 0x3e225c61, 0x38245d63, 0x32b45e63, 0x2e17565d, 0x56a860df,
    0x4f466165, 0x47e56266, 0x41cf6367, 0x3c3d6468, 0x375e5d63, 0x52316669, 0x4c0f676a, 0x4639686b,
    0x415e6367, 0x56276ae9, 0x50e76b6c, 0x4b85676d, 0x55976d6e, 0x504f6b6f, 0x5a106fee, 0x55226d70,
    0x59eb6ff0, 0x5a1d7171,
];

/// A state that stays at the probability 0.5.
const EVEN: u8 = 113;

/// Which statistics to use, out of the three arrays.
#[derive(Clone, Copy, Debug)]
enum Bin {
    Dc(usize, usize),
    Ac(usize, usize),
    Fixed,
}

impl Bin {
    fn after(self, count: usize) -> Self {
        match self {
            Self::Dc(table, at) => Self::Dc(table, at + count),
            Self::Ac(table, at) => Self::Ac(table, at + count),
            Self::Fixed => Self::Fixed,
        }
    }
}

/// `arith_entropy_decoder`
#[derive(Debug)]
pub(super) struct Arithmetic {
    /// `C`, `A` and `ct`
    base: i64,
    size: i64,
    /// -1: the data is broken, the blocks stay as they are.
    shift: i32,
    last_dc: [i32; 4],
    context: [usize; 4],
    restarts_to_go: u32,
    dc: Vec<[u8; 64]>,
    ac: Vec<[u8; 256]>,
    fixed: u8,
    range: [(u8, u8); 16],
    split: [u8; 16],
}

enum Fault {
    /// A number is too large or goes beyond the block.
    Overflow,
    Stop(Stop),
}

impl From<Stop> for Fault {
    fn from(stop: Stop) -> Self {
        Self::Stop(stop)
    }
}

type Decoded<T> = Result<T, Fault>;

impl Arithmetic {
    /// `start_pass`
    pub(super) fn new(scan: &Scan, markers: &Markers) -> Self {
        Self {
            base: 0,
            size: 0,
            shift: -16,
            last_dc: [0; 4],
            context: [0; 4],
            restarts_to_go: scan.restart_interval,
            dc: vec![[0; 64]; 16],
            ac: vec![[0; 256]; 16],
            fixed: EVEN,
            range: markers.dc_range,
            split: markers.ac_split,
        }
    }

    /// `decode_mcu`. Pillow hands the file over in parts, and this decoder
    /// cannot wait for the next one.
    pub(super) fn decode(
        &mut self,
        source: &mut Source,
        scan: &Scan,
        blocks: &mut [[i16; 64]],
    ) -> Step<()> {
        if scan.restart_interval > 0 {
            if self.restarts_to_go == 0 {
                source.read_restart().map_err(|_| Stop::Broken)?;
                self.reset(scan);
            }
            self.restarts_to_go -= 1;
        }
        if scan.progressive && scan.start == 0 && scan.high > 0 {
            for block in blocks {
                if self.bit(source, Bin::Fixed)? {
                    block[0] |= 1 << scan.low;
                }
            }
            return Ok(());
        }
        if self.shift == -1 {
            return Ok(());
        }
        match self.blocks(source, scan, blocks) {
            Ok(()) => Ok(()),
            Err(Fault::Overflow) => {
                self.shift = -1;
                Ok(())
            }
            Err(Fault::Stop(stop)) => Err(stop),
        }
    }

    /// `process_restart`
    fn reset(&mut self, scan: &Scan) {
        for slot in &scan.slots {
            if !scan.progressive || (scan.start == 0 && scan.high == 0) {
                self.dc[usize::from(slot.dc_table)].fill(0);
                self.last_dc[slot.component] = 0;
                self.context[slot.component] = 0;
            }
            if !scan.progressive || scan.start > 0 {
                self.ac[usize::from(slot.ac_table)].fill(0);
            }
        }
        (self.base, self.size, self.shift) = (0, 0, -16);
        self.restarts_to_go = scan.restart_interval;
    }

    fn blocks(
        &mut self,
        source: &mut Source,
        scan: &Scan,
        blocks: &mut [[i16; 64]],
    ) -> Decoded<()> {
        for (slot, block) in scan.slots.iter().zip(blocks) {
            if !scan.progressive || scan.start == 0 {
                self.dc_value(source, slot.component, slot.dc_table.into())?;
                block[0] = (self.last_dc[slot.component] << scan.low) as i16;
            }
            let table = usize::from(slot.ac_table);
            if !scan.progressive {
                self.ac_values(source, table, (1, 63), 0, block)?;
            } else if scan.start > 0 && scan.high == 0 {
                self.ac_values(source, table, (scan.start, scan.end), scan.low, block)?;
            } else if scan.start > 0 {
                self.ac_refine(source, table, scan, block)?;
            }
        }
        Ok(())
    }

    /// `arith_decode`
    fn bit(&mut self, source: &mut Source, bin: Bin) -> Step<bool> {
        while self.size < 0x8000 {
            self.shift -= 1;
            if self.shift < 0 {
                self.base = self.base << 8 | i64::from(next_byte(source)?);
                self.shift += 8;
                if self.shift < 0 {
                    // More bytes are needed at the start.
                    self.shift += 1;
                    if self.shift == 0 {
                        self.size = 0x8000;
                    }
                }
            }
            self.size <<= 1;
        }
        let state = match bin {
            Bin::Dc(table, at) => &mut self.dc[table][at],
            Bin::Ac(table, at) => &mut self.ac[table][at],
            Bin::Fixed => &mut self.fixed,
        };
        let mut side = *state;
        let entry = STATES[usize::from(side & 0x7f)];
        let after_less = entry as u8;
        let after_more = (entry >> 8) as u8;
        let less = i64::from(entry >> 16);
        self.size -= less;
        let limit = self.size << self.shift;
        let small = self.size < less;
        if self.base >= limit {
            self.base -= limit;
            self.size = less;
            if small {
                *state = side & 0x80 ^ after_more;
            } else {
                *state = side & 0x80 ^ after_less;
                side ^= 0x80;
            }
        } else if self.size < 0x8000 {
            if small {
                *state = side & 0x80 ^ after_less;
                side ^= 0x80;
            } else {
                *state = side & 0x80 ^ after_more;
            }
        }
        Ok(side >> 7 != 0)
    }

    /// The categories of a magnitude beyond the first ones; the bin that was
    /// the last one, and the magnitude.
    fn magnitude(&mut self, source: &mut Source, mut bin: Bin, mut m: i32) -> Decoded<(Bin, i32)> {
        while self.bit(source, bin)? {
            m <<= 1;
            if m == 0x8000 {
                return Err(Fault::Overflow);
            }
            bin = bin.after(1);
        }
        Ok((bin, m))
    }

    /// The bits below the first one of a magnitude, then the sign.
    fn value(&mut self, source: &mut Source, bin: Bin, mut m: i32, negative: bool) -> Decoded<i32> {
        let bin = bin.after(14);
        let mut v = m;
        m >>= 1;
        while m > 0 {
            if self.bit(source, bin)? {
                v |= m;
            }
            m >>= 1;
        }
        Ok(if negative { -(v + 1) } else { v + 1 })
    }

    fn dc_value(&mut self, source: &mut Source, component: usize, table: usize) -> Decoded<()> {
        let mut bin = Bin::Dc(table, self.context[component]);
        if !self.bit(source, bin)? {
            self.context[component] = 0;
            return Ok(());
        }
        let negative = self.bit(source, bin.after(1))?;
        bin = bin.after(2 + usize::from(negative));
        let mut m = 0;
        if self.bit(source, bin)? {
            (bin, m) = self.magnitude(source, Bin::Dc(table, 20), 1)?;
        }
        let (low, high) = self.range[table];
        self.context[component] = if m < (1 << low) >> 1 {
            0
        } else if m > (1 << high) >> 1 {
            12 + 4 * usize::from(negative)
        } else {
            4 + 4 * usize::from(negative)
        };
        let v = self.value(source, bin, m, negative)?;
        self.last_dc[component] = (self.last_dc[component] + v) & 0xffff;
        Ok(())
    }

    fn ac_values(
        &mut self,
        source: &mut Source,
        table: usize,
        (start, end): (usize, usize),
        low: u32,
        block: &mut [i16; 64],
    ) -> Decoded<()> {
        let mut k = start;
        while k <= end {
            let mut bin = Bin::Ac(table, 3 * (k - 1));
            if self.bit(source, bin)? {
                break;
            }
            while !self.bit(source, bin.after(1))? {
                bin = bin.after(3);
                k += 1;
                if k > end {
                    return Err(Fault::Overflow);
                }
            }
            let negative = self.bit(source, Bin::Fixed)?;
            bin = bin.after(2);
            let mut m = 0;
            if self.bit(source, bin)? {
                m = 1;
                if self.bit(source, bin)? {
                    let far = if k <= self.split[table].into() {
                        189
                    } else {
                        217
                    };
                    (bin, m) = self.magnitude(source, Bin::Ac(table, far), 2)?;
                }
            }
            let v = self.value(source, bin, m, negative)?;
            block[usize::from(NATURAL_ORDER[k])] = (v << low) as i16;
            k += 1;
        }
        Ok(())
    }

    fn ac_refine(
        &mut self,
        source: &mut Source,
        table: usize,
        scan: &Scan,
        block: &mut [i16; 64],
    ) -> Decoded<()> {
        let at = |k: usize| usize::from(NATURAL_ORDER[k]);
        let (plus, minus) = (1i16 << scan.low, -1i16 << scan.low);
        // Where the block ended before.
        let known = (1..=scan.end).rev().find(|&k| block[at(k)] != 0);
        let mut k = scan.start;
        while k <= scan.end {
            let mut bin = Bin::Ac(table, 3 * (k - 1));
            if k > known.unwrap_or(0) && self.bit(source, bin)? {
                break;
            }
            loop {
                let value = block[at(k)];
                if value != 0 {
                    if self.bit(source, bin.after(2))? {
                        let change = if value < 0 { minus } else { plus };
                        block[at(k)] = value.wrapping_add(change);
                    }
                    break;
                }
                if self.bit(source, bin.after(1))? {
                    let negative = self.bit(source, Bin::Fixed)?;
                    block[at(k)] = if negative { minus } else { plus };
                    break;
                }
                bin = bin.after(3);
                k += 1;
                if k > scan.end {
                    return Err(Fault::Overflow);
                }
            }
            k += 1;
        }
        Ok(())
    }
}

/// `get_byte` and what `arith_decode` makes of it: after a marker there are
/// only zeros.
fn next_byte(source: &mut Source) -> Step<u8> {
    if source.marker != 0 {
        return Ok(0);
    }
    let mut next = || {
        let byte = source.byte_at(source.pos).map_err(|_| Stop::Broken)?;
        source.pos += 1;
        Ok(byte)
    };
    let mut byte = next()?;
    if byte != 0xff {
        return Ok(byte);
    }
    while byte == 0xff {
        byte = next()?;
    }
    if byte == 0 {
        return Ok(0xff);
    }
    source.marker = byte;
    Ok(0)
}

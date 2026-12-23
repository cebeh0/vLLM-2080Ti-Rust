// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Deflate as zlib unpacks it. Follows `inflate.c` and `inftrees.c` of zlib
//! (zlib license, Jean-loup Gailly and Mark Adler).
//!
//! Pillow gives the PNG decoder room for one row at a time and drops the row
//! in whose call an error shows up, so it matters when zlib notices an error:
//! it reads on until it needs room for the next byte. [`Inflate::run`] stops
//! at the same places.

const WINDOW: usize = 32768;
/// Bits of the first table; longer codes are searched one bit at a time.
const FAST: u32 = 10;
const MAX_BITS: usize = 15;

/// No symbol has this code.
const INVALID: u16 = u16::MAX;

const LENGTHS: [(u16, u8); 29] = [
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 1),
    (13, 1),
    (15, 1),
    (17, 1),
    (19, 2),
    (23, 2),
    (27, 2),
    (31, 2),
    (35, 3),
    (43, 3),
    (51, 3),
    (59, 3),
    (67, 4),
    (83, 4),
    (99, 4),
    (115, 4),
    (131, 5),
    (163, 5),
    (195, 5),
    (227, 5),
    (258, 0),
];

/// The order in which the lengths of the code lengths are stored.
const ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// A canonical Huffman code, read from the low bit on.
#[derive(Clone, Debug)]
struct Code {
    /// `(symbol, length)` by the next [`FAST`] bits; length 0: a longer code.
    fast: Vec<(u16, u8)>,
    count: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl Code {
    /// `None`: zlib refuses this set of lengths. `complete` for the code of
    /// the code lengths, which may not even have a single code.
    fn new(lengths: &[u8], complete: bool) -> Option<Self> {
        let mut count = [0u16; MAX_BITS + 1];
        for &length in lengths {
            count[usize::from(length)] += 1;
        }
        let mut fast = vec![(INVALID, 0u8); 1 << FAST];
        let longest = (1..=MAX_BITS).rev().find(|&l| count[l] > 0);
        count[0] = 0;
        let Some(longest) = longest else {
            // No symbols at all: any use of the code is an error.
            fast.fill((INVALID, 1));
            return Some(Self {
                fast,
                count,
                symbols: Vec::new(),
            });
        };
        let mut left = 1i32;
        for &n in &count[1..] {
            left = (left << 1) - i32::from(n);
            if left < 0 {
                return None;
            }
        }
        if left > 0 && (complete || longest != 1) {
            return None;
        }
        let mut offsets = [0u16; MAX_BITS + 2];
        for length in 1..=MAX_BITS {
            offsets[length + 1] = offsets[length] + count[length];
        }
        let mut symbols = vec![0u16; usize::from(offsets[MAX_BITS + 1])];
        for (symbol, &length) in lengths.iter().enumerate() {
            if length > 0 {
                let at = &mut offsets[usize::from(length)];
                symbols[usize::from(*at)] = symbol as u16;
                *at += 1;
            }
        }
        if left > 0 {
            // A single code of one bit. The other bit is no code.
            fast.fill((INVALID, 1));
        }
        let (mut code, mut at) = (0u32, 0usize);
        for length in 1..=FAST {
            for _ in 0..count[length as usize] {
                let reversed = code.reverse_bits() >> (32 - length);
                for high in 0..1u32 << (FAST - length) {
                    fast[(reversed | high << length) as usize] = (symbols[at], length as u8);
                }
                at += 1;
                code += 1;
            }
            code <<= 1;
        }
        Some(Self {
            fast,
            count,
            symbols,
        })
    }

    /// The symbol at the front of `hold` and the length of its code; `None`
    /// if `bits` are too few to tell.
    fn symbol(&self, hold: u64, bits: u32) -> Option<(u16, u32)> {
        let (symbol, length) = self.fast[(hold & ((1 << FAST) - 1)) as usize];
        if length > 0 {
            return (u32::from(length) <= bits).then_some((symbol, u32::from(length)));
        }
        let (mut code, mut first, mut index) = (0u32, 0u32, 0u32);
        for length in 1..=MAX_BITS as u32 {
            if length > bits {
                return None;
            }
            code |= (hold >> (length - 1)) as u32 & 1;
            let count = u32::from(self.count[length as usize]);
            if code < first + count {
                return Some((self.symbols[(index + code - first) as usize], length));
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Some((INVALID, MAX_BITS as u32))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Head,
    /// A preset dictionary is asked for: zlib waits for it forever.
    Dictionary,
    Type,
    Stored,
    Copy,
    Table,
    Lengths,
    Symbol,
    Literal(u8),
    /// Extra bits of a length are still to come.
    Length(u16, u8),
    Distance(u16),
    DistanceExtra(u16, u16, u8),
    Match(u16, u16),
    Check,
    Done,
    Bad,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    /// The room is full or the input used up.
    More,
    End,
    Error,
}

#[derive(Clone, Debug)]
pub(crate) struct Inflate {
    state: State,
    hold: u64,
    bits: u32,
    last: bool,
    stored: usize,
    counts: (usize, usize, usize),
    lengths: Vec<u8>,
    literals: Code,
    distances: Code,
    fixed: Option<(Code, Code)>,
    window: Vec<u8>,
    written: u64,
    adler: (u32, u32),
    raw: bool,
}

impl Inflate {
    pub(crate) fn new() -> Self {
        let none = Code {
            fast: Vec::new(),
            count: [0; MAX_BITS + 1],
            symbols: Vec::new(),
        };
        Self {
            state: State::Head,
            hold: 0,
            bits: 0,
            last: false,
            stored: 0,
            counts: (0, 0, 0),
            lengths: Vec::new(),
            literals: none.clone(),
            distances: none,
            fixed: None,
            window: vec![0; WINDOW],
            written: 0,
            adler: (1, 0),
            raw: false,
        }
    }

    /// `inflateInit2(-15)`: neither the header nor the checksum of zlib.
    pub(crate) fn raw() -> Self {
        Self {
            state: State::Type,
            raw: true,
            ..Self::new()
        }
    }

    pub(crate) fn is_done(&self) -> bool {
        self.state == State::Done
    }

    /// `Z_NEED_DICT`
    pub(crate) fn needs_dictionary(&self) -> bool {
        self.state == State::Dictionary && self.bits >= 32
    }

    /// `inflate(Z_NO_FLUSH)`: reads from `input` and writes to `out` until one
    /// of them ends. Advances `input` and returns how many bytes it wrote.
    pub(crate) fn run(&mut self, input: &mut &[u8], out: &mut [u8]) -> (usize, Status) {
        let mut at = 0;
        let status = self.steps(input, out, &mut at);
        self.sum(&out[..at]);
        // zlib compares the checksum inside the call; the sum of the bytes of
        // this call is known only now.
        if status == Status::More && self.state == State::Check && self.fill(input, 32) {
            let want = (self.hold as u32).swap_bytes();
            if want != self.adler.1 << 16 | self.adler.0 {
                self.state = State::Bad;
                return (at, Status::Error);
            }
            self.drop_bits(32);
            self.state = State::Done;
            return (at, Status::End);
        }
        (at, status)
    }

    fn sum(&mut self, data: &[u8]) {
        let (mut a, mut b) = self.adler;
        for part in data.chunks(5552) {
            for &byte in part {
                a += u32::from(byte);
                b += a;
            }
            a %= 65521;
            b %= 65521;
        }
        self.adler = (a, b);
    }

    fn fill(&mut self, input: &mut &[u8], bits: u32) -> bool {
        while self.bits < bits {
            let Some((&byte, rest)) = input.split_first() else {
                return false;
            };
            self.hold |= u64::from(byte) << self.bits;
            self.bits += 8;
            *input = rest;
        }
        true
    }

    fn peek(&self, bits: u32) -> u32 {
        (self.hold & ((1u64 << bits) - 1)) as u32
    }

    fn drop_bits(&mut self, bits: u32) {
        self.hold >>= bits;
        self.bits -= bits;
    }

    fn take(&mut self, bits: u32) -> u32 {
        let value = self.peek(bits);
        self.drop_bits(bits);
        value
    }

    /// Reads just as many bytes as the symbol needs.
    fn symbol(&mut self, input: &mut &[u8], which: fn(&Self) -> &Code) -> Option<u16> {
        loop {
            if let Some((symbol, length)) = which(self).symbol(self.hold, self.bits) {
                self.drop_bits(length);
                return Some(symbol);
            }
            if !self.fill(input, self.bits + 1) {
                return None;
            }
        }
    }

    fn put(&mut self, out: &mut [u8], at: &mut usize, byte: u8) {
        out[*at] = byte;
        *at += 1;
        self.window[self.written as usize % WINDOW] = byte;
        self.written += 1;
    }

    fn bad(&mut self) -> Status {
        self.state = State::Bad;
        Status::Error
    }

    fn steps(&mut self, input: &mut &[u8], out: &mut [u8], at: &mut usize) -> Status {
        loop {
            match self.state {
                State::Head => {
                    if !self.fill(input, 16) {
                        return Status::More;
                    }
                    let head = self.peek(16);
                    if ((head & 0xff) << 8 | head >> 8) % 31 != 0
                        || head & 15 != 8
                        || head >> 4 & 15 > 7
                    {
                        return self.bad();
                    }
                    let dictionary = head >> 13 & 1 == 1;
                    self.drop_bits(16);
                    self.state = if dictionary {
                        State::Dictionary
                    } else {
                        State::Type
                    };
                }
                State::Dictionary => {
                    self.fill(input, 32);
                    return Status::More;
                }
                State::Type => {
                    if self.last {
                        self.drop_bits(self.bits & 7);
                        self.state = if self.raw { State::Done } else { State::Check };
                        continue;
                    }
                    if !self.fill(input, 3) {
                        return Status::More;
                    }
                    self.last = self.take(1) == 1;
                    self.state = match self.take(2) {
                        0 => {
                            self.drop_bits(self.bits & 7);
                            State::Stored
                        }
                        1 => {
                            self.set_fixed();
                            State::Symbol
                        }
                        2 => State::Table,
                        _ => return self.bad(),
                    };
                }
                State::Stored => {
                    if !self.fill(input, 32) {
                        return Status::More;
                    }
                    let sizes = self.take(32);
                    if sizes & 0xffff != sizes >> 16 ^ 0xffff {
                        return self.bad();
                    }
                    self.stored = (sizes & 0xffff) as usize;
                    self.state = State::Copy;
                }
                State::Copy => {
                    while self.stored > 0 {
                        // `fill` never reads past what a step needs, so no
                        // whole byte is left in `hold` here.
                        let (Some((&byte, rest)), true) = (input.split_first(), *at < out.len())
                        else {
                            return Status::More;
                        };
                        *input = rest;
                        self.put(out, at, byte);
                        self.stored -= 1;
                    }
                    self.state = State::Type;
                }
                State::Table => {
                    if !self.fill(input, 14) {
                        return Status::More;
                    }
                    let literals = self.take(5) as usize + 257;
                    let distances = self.take(5) as usize + 1;
                    let lengths = self.take(4) as usize + 4;
                    if literals > 286 || distances > 30 {
                        return self.bad();
                    }
                    self.counts = (lengths, literals, distances);
                    self.lengths.clear();
                    self.state = State::Lengths;
                }
                State::Lengths => match self.read_lengths(input) {
                    Some(true) => self.state = State::Symbol,
                    Some(false) => return self.bad(),
                    None => return Status::More,
                },
                State::Symbol => {
                    self.fast(input, out, at);
                    let Some(symbol) = self.symbol(input, |s| &s.literals) else {
                        return Status::More;
                    };
                    self.state = match symbol {
                        0..=255 => State::Literal(symbol as u8),
                        256 => State::Type,
                        257..=285 => {
                            let (base, extra) = LENGTHS[usize::from(symbol) - 257];
                            State::Length(base, extra)
                        }
                        _ => return self.bad(),
                    };
                }
                State::Literal(byte) => {
                    if *at == out.len() {
                        return Status::More;
                    }
                    self.put(out, at, byte);
                    self.state = State::Symbol;
                }
                State::Length(base, extra) => {
                    if !self.fill(input, u32::from(extra)) {
                        return Status::More;
                    }
                    self.state = State::Distance(base + self.take(u32::from(extra)) as u16);
                }
                State::Distance(length) => {
                    let Some(symbol) = self.symbol(input, |s| &s.distances) else {
                        return Status::More;
                    };
                    let Some((base, extra)) = distance(symbol) else {
                        return self.bad();
                    };
                    self.state = State::DistanceExtra(length, base, extra);
                }
                State::DistanceExtra(length, base, extra) => {
                    if !self.fill(input, u32::from(extra)) {
                        return Status::More;
                    }
                    let distance = base + self.take(u32::from(extra)) as u16;
                    self.state = State::Match(length, distance);
                }
                State::Match(length, distance) => {
                    let room = out.len() - *at;
                    if room == 0 {
                        return Status::More;
                    }
                    if u64::from(distance) > self.written {
                        return self.bad();
                    }
                    let now = usize::from(length).min(room);
                    self.copy(out, at, now, distance);
                    self.state = match length - now as u16 {
                        0 => State::Symbol,
                        rest => State::Match(rest, distance),
                    };
                }
                // `run` goes on from here.
                State::Check => return Status::More,
                State::Done => return Status::End,
                State::Bad => return Status::Error,
            }
        }
    }

    fn copy(&mut self, out: &mut [u8], at: &mut usize, length: usize, distance: u16) {
        for _ in 0..length {
            let from = (self.written - u64::from(distance)) as usize % WINDOW;
            self.put(out, at, self.window[from]);
        }
    }

    /// Symbols for which neither the input nor the room can run out.
    fn fast(&mut self, input: &mut &[u8], out: &mut [u8], at: &mut usize) {
        let all = *input;
        let mut read = 0;
        while out.len() - *at >= 258 {
            // At most 15 + 5 + 15 + 13 bits per round.
            let Some(next) = all.get(read..read + 8) else {
                break;
            };
            let next = next.try_into().map_or(0, u64::from_le_bytes);
            self.hold |= next << self.bits;
            read += ((63 - self.bits) >> 3) as usize;
            self.bits |= 56;
            let (hold, bits) = (self.hold, self.bits);
            let mut used = 0;
            let done = (|| {
                let (symbol, length) = self.literals.symbol(hold, bits)?;
                used = length;
                if symbol < 256 {
                    return Some((symbol, 0));
                }
                let (base, extra) = *LENGTHS.get(usize::from(symbol).checked_sub(257)?)?;
                let length = base + (hold >> used & ((1 << extra) - 1)) as u16;
                used += u32::from(extra);
                let (symbol, bits) = self.distances.symbol(hold >> used, bits - used)?;
                used += bits;
                let (base, extra) = distance(symbol)?;
                let distance = base + (hold >> used & ((1 << extra) - 1)) as u16;
                used += u32::from(extra);
                (u64::from(distance) <= self.written).then_some((length, distance))
            })();
            match done {
                Some((byte, 0)) => {
                    self.drop_bits(used);
                    self.put(out, at, byte as u8);
                }
                Some((length, distance)) => {
                    self.drop_bits(used);
                    self.copy(out, at, usize::from(length), distance);
                }
                // The end of the block or an error: the slow path knows.
                None => break,
            }
        }
        // Whole bytes go back, so that `hold` has what the slow path expects.
        // The start of a symbol may have been there before.
        let back = (self.bits as usize >> 3).min(read);
        self.bits -= 8 * back as u32;
        self.hold &= (1 << self.bits) - 1;
        *input = &all[read - back..];
    }

    /// `Some(false)`: refused; `None`: more input is needed.
    fn read_lengths(&mut self, input: &mut &[u8]) -> Option<bool> {
        let (lengths, literals, distances) = self.counts;
        // The first 19 are the lengths of the code the others are written in.
        while self.lengths.len() < lengths {
            if !self.fill(input, 3) {
                return None;
            }
            let length = self.take(3) as u8;
            self.lengths.push(length);
        }
        if self.lengths.len() < 19 {
            self.lengths.resize(19, 0);
        }
        if self.lengths.len() == 19 {
            let mut own = [0u8; 19];
            for (&at, &length) in ORDER.iter().zip(&self.lengths) {
                own[at] = length;
            }
            // Lengths above 7 do not exist, so every symbol is found at once.
            match Code::new(&own, true) {
                Some(code) => self.literals = code,
                None => return Some(false),
            }
        }
        while self.lengths.len() < 19 + literals + distances {
            let (symbol, length) = loop {
                match self.literals.symbol(self.hold, self.bits) {
                    Some(found) => break found,
                    None if !self.fill(input, self.bits + 1) => return None,
                    None => {}
                }
            };
            let (extra, base) = match symbol {
                0..=15 => {
                    self.drop_bits(length);
                    self.lengths.push(symbol as u8);
                    continue;
                }
                16 => (2, 3),
                17 => (3, 3),
                18 => (7, 11),
                // zlib takes the entry of an empty code for the length 0.
                _ => {
                    self.drop_bits(length);
                    self.lengths.push(0);
                    continue;
                }
            };
            if !self.fill(input, length + extra) {
                return None;
            }
            self.drop_bits(length);
            let value = match symbol {
                16 if self.lengths.len() == 19 => return Some(false),
                16 => self.lengths[self.lengths.len() - 1],
                _ => 0,
            };
            let count = base + self.take(extra) as usize;
            if self.lengths.len() + count > 19 + literals + distances {
                return Some(false);
            }
            self.lengths.resize(self.lengths.len() + count, value);
        }
        let (own_literals, own_distances) = self.lengths[19..].split_at(literals);
        if own_literals[256] == 0 {
            return Some(false);
        }
        let (Some(literals), Some(distances)) = (
            Code::new(own_literals, false),
            Code::new(own_distances, false),
        ) else {
            return Some(false);
        };
        (self.literals, self.distances) = (literals, distances);
        Some(true)
    }

    fn set_fixed(&mut self) {
        let (literals, distances) = self
            .fixed
            .get_or_insert_with(|| {
                let mut lengths = [8u8; 288];
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                // Both sets are complete.
                let code = |lengths: &[u8]| Code::new(lengths, true).expect("a fixed code");
                (code(&lengths), code(&[5; 32]))
            })
            .clone();
        (self.literals, self.distances) = (literals, distances);
    }
}

/// Base and extra bits of a distance symbol.
fn distance(symbol: u16) -> Option<(u16, u8)> {
    match symbol {
        0..=3 => Some((symbol + 1, 0)),
        4..=29 => {
            let extra = symbol / 2 - 1;
            Some((((2 + symbol % 2) << extra) + 1, extra as u8))
        }
        _ => None,
    }
}

/// `zlib.decompressobj().decompress(data, limit)`
/// zlib's `crc32`: goes on from the sum of what came before, first 0.
pub(crate) fn crc32(crc: u32, data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut value = i as u32;
            let mut bit = 0;
            while bit < 8 {
                value = if value & 1 == 1 {
                    value >> 1 ^ 0xedb8_8320
                } else {
                    value >> 1
                };
                bit += 1;
            }
            table[i] = value;
            i += 1;
        }
        table
    };
    let step = |crc: u32, &byte: &u8| crc >> 8 ^ TABLE[usize::from(crc as u8 ^ byte)];
    !data.iter().fold(!crc, step)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Unpacked {
    Data(Vec<u8>),
    /// More than `limit`, or input left when it was reached.
    TooLarge,
    /// `zlib.error`
    Error,
}

pub(crate) fn unpack(data: &[u8], limit: usize) -> Unpacked {
    let (mut inflate, mut input, mut out) = (Inflate::new(), data, Vec::new());
    loop {
        let start = out.len();
        out.resize((start + (start.max(4096))).min(limit), 0);
        let (written, status) = inflate.run(&mut input, &mut out[start..]);
        let full = start + written == out.len();
        out.truncate(start + written);
        match status {
            Status::Error => return Unpacked::Error,
            Status::More if inflate.needs_dictionary() => return Unpacked::Error,
            Status::End => return Unpacked::Data(out),
            Status::More if !full => return Unpacked::Data(out),
            Status::More if out.len() == limit => {
                return if input.is_empty() {
                    Unpacked::Data(out)
                } else {
                    Unpacked::TooLarge
                };
            }
            Status::More => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `zlib.compress(b"hello hello hello hello\n" * 3)`
    const HELLO: &[u8] = &[
        0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x27, 0xb9, 0x30, 0x44, 0x08,
        0x88, 0x03, 0x00, 0xc6, 0xb7, 0x1a, 0x2f,
    ];

    #[test]
    fn a_stored_block() {
        let data = b"\x78\x01\x01\x03\x00\xfc\xffabc\x02\x4d\x01\x27";
        assert_eq!(unpack(data, 100), Unpacked::Data(b"abc".to_vec()));
        assert_eq!(unpack(&data[..9], 100), Unpacked::Data(b"ab".to_vec()));
        assert_eq!(unpack(data, 2), Unpacked::TooLarge);
        let mut wrong = data.to_vec();
        wrong[12] ^= 1;
        assert_eq!(unpack(&wrong, 100), Unpacked::Error);
    }

    #[test]
    fn a_code_has_to_be_complete() {
        let mut lengths: Vec<u8> = (1..=15).collect();
        assert!(Code::new(&lengths, false).is_none(), "one code is free");
        lengths.push(15);
        assert!(Code::new(&lengths, false).is_some());
        lengths.push(15);
        assert!(Code::new(&lengths, false).is_none(), "one too many");
        assert!(Code::new(&[0, 1], false).is_some());
        assert!(Code::new(&[0, 1], true).is_none());
        assert!(Code::new(&[0, 2], false).is_none());
    }

    #[test]
    fn a_row_is_lost_when_the_error_follows_it() {
        // The checksum is read as soon as the last byte is out.
        let mut wrong = b"\x78\x01\x01\x03\x00\xfc\xffabc\x02\x4d\x01\x27".to_vec();
        wrong[10] ^= 1;
        let mut inflate = Inflate::new();
        let (mut input, mut row) = (&wrong[..], [0; 2]);
        assert_eq!(inflate.run(&mut input, &mut row), (2, Status::More));
        assert_eq!(inflate.run(&mut input, &mut row[..1]), (1, Status::Error));
    }

    #[test]
    fn matches_reach_back_over_calls() {
        let mut inflate = Inflate::new();
        let (mut input, mut out) = (HELLO, Vec::new());
        loop {
            let mut part = [0; 5];
            let (n, status) = inflate.run(&mut input, &mut part);
            out.extend_from_slice(&part[..n]);
            match status {
                Status::More => assert_eq!(n, 5),
                Status::End => break,
                Status::Error => panic!("after {out:?}"),
            }
        }
        assert_eq!(out, b"hello hello hello hello\n".repeat(3));
    }

    #[test]
    fn distances_and_lengths() {
        assert_eq!(distance(3), Some((4, 0)));
        assert_eq!(distance(4), Some((5, 1)));
        assert_eq!(distance(29), Some((24577, 13)));
        assert_eq!(distance(30), None);
    }

    #[test]
    fn sets_of_lengths() {
        assert!(Code::new(&[1, 1], false).is_some());
        assert!(Code::new(&[1, 1, 1], false).is_none(), "too many");
        assert!(Code::new(&[2, 2], false).is_none(), "too few");
        assert!(Code::new(&[1, 0], false).is_some(), "a single code");
        assert!(Code::new(&[1, 0], true).is_none(), "but not for lengths");
        assert_eq!(
            Code::new(&[0, 0], false).unwrap().symbol(0, 1),
            Some((INVALID, 1))
        );
    }
}

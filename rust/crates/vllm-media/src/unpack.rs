// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `Content-Encoding: gzip` and `deflate`, as the HTTP client of the
//! reference takes them (aiohttp's `DeflateBuffer` over zlib): one packed
//! stream may follow the other, and gzip may end anywhere.

use crate::image::{crc32, Inflate, Status};

/// `MAX_DECOMPRESS_MEMBERS`, for the data of one call.
const MAX_MEMBERS: usize = 1024;

/// Where the bytes around the packed data of gzip stand.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    /// The ten bytes at the start
    Start,
    ExtraSize,
    Extra(u16),
    Name,
    Comment,
    Check,
    Data,
    /// The checksum and the size
    End,
}

/// This cannot be unpacked.
#[derive(Debug, PartialEq)]
pub(crate) struct Corrupt;

impl std::fmt::Display for Corrupt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the packed data is corrupt")
    }
}

impl std::error::Error for Corrupt {}

#[derive(Debug)]
pub(crate) struct Unpacker {
    is_gzip: bool,
    /// `deflate` without the header of zlib; known with the first byte.
    raw: Option<bool>,
    inflate: Inflate,
    part: Part,
    flags: u8,
    /// Bytes of a part that is not complete.
    held: Vec<u8>,
    /// Of the header while it is read, then of the data.
    crc: u32,
    size: u32,
    room: Vec<u8>,
}

impl Unpacker {
    pub fn new(is_gzip: bool) -> Self {
        Self {
            is_gzip,
            raw: is_gzip.then_some(true),
            inflate: Inflate::new(),
            part: if is_gzip { Part::Start } else { Part::Data },
            flags: 0,
            held: Vec::new(),
            crc: 0,
            size: 0,
            room: vec![0; 65536],
        }
    }

    /// Whether the data may end here.
    pub fn may_end(&self) -> bool {
        self.is_gzip || self.raw.is_none() || self.inflate.is_done()
    }

    fn start_member(&mut self) {
        if self.is_gzip {
            self.part = Part::Start;
            self.crc = 0;
        } else {
            self.enter(Part::Data);
        }
    }

    fn enter(&mut self, part: Part) {
        self.part = part;
        if part == Part::Data {
            (self.crc, self.size) = (0, 0);
            self.inflate = match self.raw {
                Some(true) => Inflate::raw(),
                _ => Inflate::new(),
            };
        }
    }

    /// The part behind this one.
    fn after(&self, part: Part) -> Part {
        const PARTS: [(u8, Part); 4] = [
            (4, Part::ExtraSize),
            (8, Part::Name),
            (16, Part::Comment),
            (2, Part::Check),
        ];
        let from = match part {
            Part::Start => 0,
            Part::ExtraSize | Part::Extra(_) => 1,
            Part::Name => 2,
            Part::Comment => 3,
            _ => 4,
        };
        let mut there = PARTS[from..]
            .iter()
            .filter(|(flag, _)| self.flags & flag != 0);
        there.next().map_or(Part::Data, |&(_, part)| part)
    }

    /// Unpacks `data` into `sink`.
    pub fn push<E: From<Corrupt>>(
        &mut self,
        mut data: &[u8],
        sink: &mut dyn FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        let Some(&first) = data.first() else {
            return Ok(());
        };
        if self.raw.is_none() {
            self.raw = Some(first & 15 != 8);
            self.enter(Part::Data);
        }
        if self.is_gzip && self.part == Part::Data && self.inflate.is_done() {
            // A stream that ended with the last call is no longer counted,
            // unlike with `deflate`.
            self.start_member();
        }
        let mut members = 1;
        while !data.is_empty() {
            if self.part != Part::Data {
                self.header(&mut data)?;
                continue;
            }
            if self.inflate.is_done() {
                members += 1;
                if members > MAX_MEMBERS {
                    return Err(Corrupt.into());
                }
                self.start_member();
                continue;
            }
            loop {
                let (written, status) = self.inflate.run(&mut data, &mut self.room);
                let made = &self.room[..written];
                if self.is_gzip {
                    self.crc = crc32(self.crc, made);
                    self.size = self.size.wrapping_add(written as u32);
                }
                if status == Status::Error || self.inflate.needs_dictionary() {
                    return Err(Corrupt.into());
                }
                if written > 0 {
                    sink(made)?;
                }
                if status == Status::End {
                    if self.is_gzip {
                        self.part = Part::End;
                    }
                    break;
                }
                if written < self.room.len() {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Reads one part around the packed data, or what is there of it.
    fn header(&mut self, data: &mut &[u8]) -> Result<(), Corrupt> {
        if matches!(self.part, Part::Name | Part::Comment) {
            let end = data.iter().position(|&byte| byte == 0);
            let (text, rest) = data.split_at(end.map_or(data.len(), |at| at + 1));
            self.crc = crc32(self.crc, text);
            *data = rest;
            if end.is_some() {
                self.enter(self.after(self.part));
            }
            return Ok(());
        }
        let size = match self.part {
            Part::Start => 10,
            Part::Extra(size) => usize::from(size),
            Part::End => 8,
            _ => 2,
        };
        let (now, rest) = data.split_at((size - self.held.len()).min(data.len()));
        self.held.extend_from_slice(now);
        *data = rest;
        if self.part == Part::Start {
            // zlib looks at these as soon as they are there.
            let held = &self.held;
            if held.len() >= 2 && held[..2] != [0x1f, 0x8b]
                || held.len() >= 4 && (held[2] != 8 || held[3] & 0xe0 != 0)
            {
                return Err(Corrupt);
            }
        }
        if self.held.len() < size {
            return Ok(());
        }
        let held = std::mem::take(&mut self.held);
        let word = |at: usize| u16::from_le_bytes([held[at], held[at + 1]]);
        let next = match self.part {
            Part::Check if word(0) != self.crc as u16 => return Err(Corrupt),
            Part::End => {
                let sum = [self.crc.to_le_bytes(), self.size.to_le_bytes()].concat();
                self.part = Part::Data;
                return if held == sum { Ok(()) } else { Err(Corrupt) };
            }
            Part::Start => {
                self.flags = held[3];
                self.after(Part::Start)
            }
            Part::ExtraSize if word(0) > 0 => Part::Extra(word(0)),
            part => self.after(part),
        };
        self.crc = crc32(self.crc, &held);
        self.enter(next);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `zlib.compressobj(wbits=-15)` for `b"hello hello hello hello\n"`
    const RAW: &[u8] = &[
        0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x27, 0xb9, 0x00,
    ];

    fn unpack(is_gzip: bool, pieces: &[&[u8]]) -> Result<(Vec<u8>, bool), Corrupt> {
        let (mut unpacker, mut all) = (Unpacker::new(is_gzip), Vec::new());
        for piece in pieces {
            unpacker.push(piece, &mut |made| {
                all.extend_from_slice(made);
                Ok::<_, Corrupt>(())
            })?;
        }
        Ok((all, unpacker.may_end()))
    }

    #[test]
    fn deflate_without_a_header() {
        let text = b"hello hello hello hello\n".to_vec();
        assert_eq!(unpack(false, &[RAW]), Ok((text.clone(), true)));
        let bytes: Vec<&[u8]> = RAW.chunks(1).collect();
        assert_eq!(unpack(false, &bytes), Ok((text.clone(), true)));
        assert_eq!(
            unpack(false, &[RAW, RAW]),
            Ok(([text.clone(), text].concat(), true))
        );
        assert_eq!(unpack(false, &[&RAW[..9]]).map(|(_, end)| end), Ok(false));
        assert_eq!(unpack(false, &[]), Ok((Vec::new(), true)));
    }

    #[test]
    fn gzip_may_end_anywhere() {
        let head = [0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3];
        assert_eq!(unpack(true, &[&head[..1]]), Ok((Vec::new(), true)));
        assert_eq!(unpack(true, &[&head]), Ok((Vec::new(), true)));
        let text = b"hello hello hello hello\n".to_vec();
        assert_eq!(unpack(true, &[&head, RAW]), Ok((text, true)));
        assert_eq!(unpack(true, &[&head, RAW, &[0; 8]]), Err(Corrupt));
        assert_eq!(unpack(true, &[b"\n"]), Ok((Vec::new(), true)));
        assert_eq!(unpack(true, &[b"\n\n"]), Err(Corrupt));
    }

    /// The limit is one of the data of a call, not of all of it. With
    /// `deflate` a stream that ended before counts. As aiohttp 3.14.5 does it.
    #[test]
    fn so_many_streams_at_once() {
        // `gzip.compress(b"", mtime=0)` without the system, `zlib.compress(b"")`
        let gzip = [
            0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let deflate = [0x78, 0x9c, 3, 0, 0, 0, 0, 1];
        for (counts, gzip_passes, deflate_passes) in [
            (&[1024][..], true, true),
            (&[1025], false, false),
            (&[1024, 1], true, true),
            (&[1, 1023], true, true),
            (&[1, 1024], true, false),
            (&[1, 1025], false, false),
            (&[1024, 1024], true, false),
        ] {
            for (is_gzip, stream, passes) in [
                (true, &gzip[..], gzip_passes),
                (false, &deflate[..], deflate_passes),
            ] {
                let pieces: Vec<_> = counts.iter().map(|&count| stream.repeat(count)).collect();
                let pieces: Vec<&[u8]> = pieces.iter().map(Vec::as_slice).collect();
                let want = passes.then(|| (Vec::new(), true)).ok_or(Corrupt);
                assert_eq!(unpack(is_gzip, &pieces), want, "{is_gzip} {counts:?}");
            }
        }
    }
}

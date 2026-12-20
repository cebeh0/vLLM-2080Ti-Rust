// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A pool of KV-cache blocks inside a rank's cache buffer: `blocks` blocks
//! of `page_bytes` each from byte `base`. With the shared plan every
//! KV-cache group's layers sit in the same blocks of the whole buffer; with
//! the compact QSA plan (`_get_compact_qsa_configs`, NVFP4 KV) each group
//! has its own pool with its own page size, one after the other in the
//! buffer. A layer's state is a region at a fixed offset of every block.

use vllm_sys::{DType, Error, Result, Tensor};

use crate::ops;

#[derive(Debug, Clone, Copy)]
pub struct Pages<'a> {
    buffer: &'a Tensor,
    base: i64,
    page_bytes: i64,
    blocks: i64,
}

impl<'a> Pages<'a> {
    /// `blocks` blocks of `page_bytes` from byte `base` of the 1-D uint8
    /// `buffer`.
    pub fn new(buffer: &'a Tensor, base: i64, page_bytes: i64, blocks: i64) -> Result<Self> {
        if buffer.dtype()? != DType::U8 || buffer.sizes()?.len() != 1 {
            return Err(Error::new("KV-cache pages must be 1-D uint8"));
        }
        let bytes = buffer.numel()?;
        if base < 0 || page_bytes <= 0 || blocks <= 0 || base + blocks * page_bytes > bytes {
            return Err(Error::new(format!(
                "{blocks} blocks of {page_bytes} bytes from byte {base} in {bytes} bytes"
            )));
        }
        Ok(Self {
            buffer,
            base,
            page_bytes,
            blocks,
        })
    }

    /// The whole buffer in blocks of `page_bytes` (the shared plan).
    pub fn whole(buffer: &'a Tensor, page_bytes: i64) -> Result<Self> {
        let bytes = buffer.numel()?;
        if page_bytes <= 0 || bytes % page_bytes != 0 {
            return Err(Error::new(format!(
                "{bytes} cache bytes in pages of {page_bytes}"
            )));
        }
        Self::new(buffer, 0, page_bytes, bytes / page_bytes)
    }

    pub fn page_bytes(&self) -> i64 {
        self.page_bytes
    }

    pub fn blocks(&self) -> i64 {
        self.blocks
    }

    /// The byte address in the buffer of `offset` in block 0, for a region
    /// of `len` bytes that every block holds at `offset`, read as elements
    /// of `align` bytes: the region must fit the page, and the address and
    /// the page stride must be multiples of `align`.
    pub fn region(&self, what: &str, offset: i64, len: i64, align: i64) -> Result<i64> {
        let address = self.base + offset;
        if offset < 0 || offset + len > self.page_bytes {
            return Err(Error::new(format!(
                "{what} [{offset}, {}) outside a page of {} bytes",
                offset + len,
                self.page_bytes
            )));
        }
        if address % align != 0 || self.page_bytes % align != 0 {
            return Err(Error::new(format!(
                "{what} at byte {address} in pages of {} bytes is not {align}-byte aligned",
                self.page_bytes
            )));
        }
        Ok(address)
    }

    /// The buffer as `dtype` elements, for views of a region.
    pub fn elements(&self, dtype: DType) -> Result<Tensor> {
        if dtype == DType::U8 {
            self.buffer.shallow_clone()
        } else {
            ops::view_dtype(self.buffer, dtype)
        }
    }
}

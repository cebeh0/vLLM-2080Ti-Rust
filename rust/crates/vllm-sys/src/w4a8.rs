// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The products of Muse Glimmer's fractional INT4 weights with INT8
//! activations: `w4a8.cu` of the fork behind the operators of
//! `sm75_muse_ops.cpp`, used as `w4a8.py` beside it uses them. The operators
//! exist once [`crate::library::load_sm75_muse`] has run.
//!
//! [`PeerExchange`] is `PeerAllReduce.run_fused`: while a rank computes a large
//! product, a second stream copies the finished rows into the other rank's
//! memory. The norm behind the product adds both parts ([`SentProduct`]). The
//! other method, `run`, whose last kernel adds them, is for products of 512
//! rows without a norm behind them. The routes have none.
//!
//! Three things differ from the reference; none of them changes a result.
//!
//! - The numbers that order the chunks start again before they overflow. In
//!   the reference they reach 2^31 after some 2.6 billion prompt tokens, and
//!   from then on no kernel waits for its peer any more.
//! - There is one receive slot more than its eight. A layer whose MLP runs in
//!   eight chunks has nine products on their way, and the ninth would go into
//!   the slot of the first, which a rank that fell behind has not read yet.
//! - [`PeerExchange::settle`] keeps the memory of a sent product until it is
//!   copied. The norms wait for the peer's rows only, not for the own copy.

use std::cell::Cell;
use std::fmt;
use std::sync::OnceLock;

use crate::cuda;
use crate::dist::{create_shared_buffer, free_shared_buffer, single_tensor, ProcessGroup};
use crate::error::{Error, Result};
use crate::op::{Arg, Operator, Value};
use crate::stream::Stream;
use crate::tensor::{DType, Tensor};

/// The rows that a flag stands for (`chunk_rows` of `get_peer_comm`).
pub const CHUNK_ROWS: i64 = 128;
/// The most rows of a product that is exchanged (`max_rows`).
pub const MAX_ROWS: i64 = 2048;

/// The products that can be on their way at once: that of the attention and
/// one for each of the eight chunks of the MLP behind it.
const SLOTS: i64 = 9;
/// `_FLAG_REGION_BYTES`, of which the kernels use an eighth.
const FLAG_BYTES: i64 = 4096;
/// Two sets of flags; see [`PeerExchange::sequence`].
const FLAG_SETS: i64 = 2;
// The kernels use 64 flags that the peer writes, and 64 behind them.
const _: () = assert!(2 * 64 * 4 <= FLAG_BYTES / FLAG_SETS);

struct Ops {
    repack: Operator,
    quantize: Operator,
    norm_quantize: Operator,
    silu_quantize: Operator,
    gemm: Operator,
    gemm_send: Operator,
    sum_norm_quantize: Operator,
    sum_norm: Operator,
    enable_peer: Operator,
    zero: Operator,
}

fn ops() -> Result<&'static Ops> {
    static OPS: OnceLock<Ops> = OnceLock::new();
    if let Some(ops) = OPS.get() {
        return Ok(ops);
    }
    let find = |name: &str| Operator::find(&format!("sm75_muse::w4a8_{name}"), "");
    let ops = Ops {
        repack: find("repack")?,
        quantize: find("quantize")?,
        norm_quantize: find("norm_quantize")?,
        silu_quantize: find("silu_quantize")?,
        gemm: find("gemm")?,
        gemm_send: find("gemm_send")?,
        sum_norm_quantize: find("sum_norm_quantize")?,
        sum_norm: find("sum_norm")?,
        enable_peer: find("enable_peer")?,
        zero: find("zero")?,
    };
    Ok(OPS.get_or_init(|| ops))
}

fn int(address: u64) -> Result<i64> {
    i64::try_from(address).map_err(|_| Error::new("device pointer does not fit int"))
}

/// A weight in the layout of the kernels (`repack_weights`).
#[derive(Debug)]
pub struct PackedWeight {
    /// uint8: the codes of all outputs, padded to a multiple of 128.
    pub codes: Tensor,
    /// int32: scale and offset of every group of 256 inputs, two FP16 each.
    pub params: Tensor,
    pub outputs: i64,
    pub inputs: i64,
}

impl PackedWeight {
    /// Repacks `packed`, uint8 `[outputs, inputs / 2]` with the lower half of
    /// a byte first, and its FP16 `scale` and `offset` `[outputs, inputs /
    /// 256]`: an entry of the matrix is `(code + offset) * scale`.
    pub fn repack(packed: &Tensor, scale: &Tensor, offset: &Tensor) -> Result<Self> {
        let [outputs, half] = packed.sizes()?[..] else {
            return Err(Error::new("a packed weight has two dimensions"));
        };
        let args = [packed, scale, offset].map(Arg::Tensor);
        let mut values = ops()?.repack.call(&args)?.into_iter();
        match (values.next(), values.next(), values.next()) {
            (Some(Value::Tensor(codes)), Some(Value::Tensor(params)), None) => Ok(Self {
                codes,
                params,
                outputs,
                inputs: 2 * half,
            }),
            (first, ..) => Err(Error::new(format!("w4a8_repack returned {first:?}"))),
        }
    }

    /// The product of every row with this weight, FP16 `[rows, outputs]`
    /// (`gemm`).
    pub fn product(&self, x: &QuantizedRows) -> Result<Tensor> {
        self.check(x)?;
        let out = ops()?.gemm.call(&[
            Arg::Tensor(&self.codes),
            Arg::Tensor(&self.params),
            Arg::Tensor(&x.codes),
            Arg::Tensor(&x.sums),
            Arg::Tensor(&x.scales),
            Arg::Int(self.outputs),
            Arg::Int(self.inputs),
        ])?;
        single_tensor("w4a8_gemm", out)
    }

    fn check(&self, x: &QuantizedRows) -> Result<()> {
        if x.inputs != self.inputs {
            return Err(Error::new(format!(
                "rows of {} for a weight of {} inputs",
                x.inputs, self.inputs
            )));
        }
        Ok(())
    }
}

/// Rows of activations in eight bits, each with a scale of its own.
#[derive(Debug)]
pub struct QuantizedRows {
    /// uint8 `[rows, padded to a multiple of 64, * inputs]`.
    pub codes: Tensor,
    /// int32: the sum of the codes of every group of 256 inputs.
    pub sums: Tensor,
    /// float32 `[rows]`.
    pub scales: Tensor,
    pub rows: i64,
    pub inputs: i64,
}

impl QuantizedRows {
    fn from_values(name: &str, values: Vec<Value>, rows: i64, inputs: i64) -> Result<Self> {
        let mut values = values.into_iter();
        match (values.next(), values.next(), values.next(), values.next()) {
            (
                Some(Value::Tensor(codes)),
                Some(Value::Tensor(sums)),
                Some(Value::Tensor(scales)),
                None,
            ) => Ok(Self {
                codes,
                sums,
                scales,
                rows,
                inputs,
            }),
            (first, ..) => Err(Error::new(format!("{name} returned {first:?}"))),
        }
    }

    /// The FP16 `[rows, inputs]` `x` (`quantize_activations`).
    pub fn of(x: &Tensor) -> Result<Self> {
        let (rows, inputs) = matrix(x)?;
        let out = ops()?.quantize.call(&[Arg::Tensor(x)])?;
        Self::from_values("w4a8_quantize", out, rows, inputs)
    }

    /// `(1 + weight) * x / rms(x)` of the hidden states `x`
    /// (`norm_quantize`).
    pub fn normed(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Self> {
        let (rows, inputs) = matrix(x)?;
        let args = [Arg::Tensor(x), Arg::Tensor(weight), Arg::Double(eps)];
        let out = ops()?.norm_quantize.call(&args)?;
        Self::from_values("w4a8_norm_quantize", out, rows, inputs)
    }

    /// `silu(gate) * up` of the halves of `gate_up` (`silu_quantize`).
    pub fn activated(gate_up: &Tensor) -> Result<Self> {
        let (rows, both) = matrix(gate_up)?;
        let out = ops()?.silu_quantize.call(&[Arg::Tensor(gate_up)])?;
        Self::from_values("w4a8_silu_quantize", out, rows, both / 2)
    }
}

fn matrix(x: &Tensor) -> Result<(i64, i64)> {
    match x.sizes()?[..] {
        [rows, columns] => Ok((rows, columns)),
        ref other => Err(Error::new(format!("activations of shape {other:?}"))),
    }
}

/// Where the next product goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Place {
    slot: i64,
    /// The set of flags in use.
    flags: i64,
    /// The number of its first chunk.
    sequence: i64,
}

impl Place {
    /// The place behind a product of `chunks` chunks.
    fn after(self, chunks: i64) -> Self {
        Self {
            slot: (self.slot + 1) % SLOTS,
            sequence: self.sequence + chunks,
            ..self
        }
    }
}

/// `PeerAllReduce` of one of two ranks for products of `outputs` columns.
///
/// Both ranks make the same calls in the same order. The kernels wait for the
/// peer without a time limit. None of this may be captured into a graph, which
/// would keep the numbers of its capture.
pub struct PeerExchange {
    device: i32,
    peer: i32,
    outputs: i64,
    /// This rank's memory and the peer's: the receive slots, then the flags.
    own: i64,
    theirs: i64,
    copy: Stream,
    next: Cell<Place>,
    /// The largest number of a chunk.
    last: i64,
}

impl PeerExchange {
    /// `PeerAllReduce.__init__`. All ranks of `group` call it together, each
    /// on its current device; `devices[r]` is the device of rank `r`.
    pub fn new(group: &ProcessGroup, devices: &[i32], outputs: i64) -> Result<Self> {
        Self::with_last(group, devices, outputs, i64::from(i32::MAX))
    }

    /// [`PeerExchange::new`] whose numbers start again after `last`, for a
    /// test. It must leave room for a product.
    pub fn with_last(
        group: &ProcessGroup,
        devices: &[i32],
        outputs: i64,
        last: i64,
    ) -> Result<Self> {
        let (&[_, _], rank) = (devices, group.rank()) else {
            return Err(Error::new(format!(
                "the exchange is for two ranks, not {}",
                devices.len()
            )));
        };
        let (device, peer) = (devices[rank], devices[1 - rank]);
        if group.world_size() != devices.len() || device == peer {
            return Err(Error::new(format!(
                "an exchange of {} ranks on devices {devices:?}",
                group.world_size()
            )));
        }
        let bounds = MAX_ROWS / CHUNK_ROWS..=i64::from(i32::MAX);
        if outputs < 1 || !bounds.contains(&last) {
            return Err(Error::new(format!(
                "an exchange of {outputs} columns, {last} chunks"
            )));
        }
        cuda::require_current_device(device, "exchange of products")?;
        ops()?.enable_peer.call(&[Arg::Int(i64::from(peer))])?;
        let bytes = SLOTS * slot_bytes(outputs) + FLAG_BYTES;
        // Zeroed before a peer gets the handle: no number of its chunks is lost.
        let shared = create_shared_buffer(group, bytes)?;
        let this = Self {
            device,
            peer,
            outputs,
            own: int(shared[rank])?,
            theirs: int(shared[1 - rank])?,
            copy: Stream::from_pool(device, 0)?,
            next: Cell::new(Place {
                slot: 0,
                flags: 0,
                sequence: 1,
            }),
            last,
        };
        cuda::synchronize(device)?;
        group.all_gather(&[])?;
        Ok(this)
    }

    /// Whether a product of `rows` rows and `outputs` columns can be
    /// exchanged (`fits`).
    pub fn takes(&self, rows: i64, outputs: i64) -> bool {
        (1..=MAX_ROWS).contains(&rows) && outputs == self.outputs
    }

    /// Lets the later work of the current stream wait until everything that
    /// was sent is copied.
    pub fn settle(&self) -> Result<()> {
        Stream::current(self.device)?.wait_stream(self.copy)
    }

    /// `weight`'s product with `x`, on its way to the peer (`run_fused`). The
    /// caller calls [`PeerExchange::settle`] before it lets go of it.
    pub fn send(&self, weight: &PackedWeight, x: &QuantizedRows) -> Result<SentProduct> {
        weight.check(x)?;
        if !self.takes(x.rows, weight.outputs) {
            return Err(Error::new(format!(
                "a product of {} rows and {} columns for an exchange of {} columns",
                x.rows, weight.outputs, self.outputs
            )));
        }
        if Stream::current(self.device)?.is_capturing()? {
            return Err(Error::new("an exchange cannot be part of a graph"));
        }
        let chunks = chunks(x.rows);
        let place = self.sequence(chunks)?;
        let slot = place.slot * slot_bytes(self.outputs);
        let flags = SLOTS * slot_bytes(self.outputs) + place.flags * (FLAG_BYTES / FLAG_SETS);
        let part = ops()?.gemm_send.call(&[
            Arg::Tensor(&weight.codes),
            Arg::Tensor(&weight.params),
            Arg::Tensor(&x.codes),
            Arg::Tensor(&x.sums),
            Arg::Tensor(&x.scales),
            Arg::Int(weight.outputs),
            Arg::Int(weight.inputs),
            Arg::Int(self.own + slot),
            Arg::Int(self.theirs + slot),
            Arg::Int(self.own + flags),
            Arg::Int(self.theirs + flags),
            Arg::Int(place.sequence),
            Arg::Int(CHUNK_ROWS),
            Arg::Int(i64::from(self.peer)),
            Arg::Stream(self.copy),
        ])?;
        self.next.set(place.after(chunks));
        Ok(SentProduct {
            part: single_tensor("w4a8_gemm_send", part)?,
            received: self.own + slot,
            flags: self.own + flags,
            sequence: place.sequence,
        })
    }

    /// The place of a product of `chunks` chunks. When its numbers would pass
    /// the largest, they start again at 1 with the other set of flags, which
    /// holds zeros. The set used so far is zeroed for the next time: once the
    /// device is idle, all of the peer's chunks have come in, for a kernel has
    /// waited for each of them.
    fn sequence(&self, chunks: i64) -> Result<Place> {
        let place = self.next.get();
        if place.sequence + chunks - 1 <= self.last {
            return Ok(place);
        }
        cuda::synchronize(self.device)?;
        let bytes = FLAG_BYTES / FLAG_SETS;
        let used = self.own + SLOTS * slot_bytes(self.outputs) + place.flags * bytes;
        (ops()?.zero).call(&[Arg::Int(used), Arg::Int(bytes)])?;
        cuda::synchronize(self.device)?;
        Ok(Place {
            slot: place.slot,
            flags: (place.flags + 1) % FLAG_SETS,
            sequence: 1,
        })
    }
}

impl Drop for PeerExchange {
    /// Frees this rank's memory, which the peer does not use any more but may
    /// still have mapped, like [`crate::dist::CustomAllReduce`]. Errors cannot
    /// be reported from drop.
    fn drop(&mut self) {
        let _ = cuda::synchronize(self.device);
        if let Ok(own) = u64::try_from(self.own) {
            let _ = free_shared_buffer(own);
        }
    }
}

impl fmt::Debug for PeerExchange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PeerExchange")
            .field("device", &self.device)
            .field("peer", &self.peer)
            .field("outputs", &self.outputs)
            .field("next", &self.next.get())
            .finish_non_exhaustive()
    }
}

fn slot_bytes(outputs: i64) -> i64 {
    MAX_ROWS * outputs * DType::F16.size_in_bytes() as i64
}

fn chunks(rows: i64) -> i64 {
    (rows + CHUNK_ROWS - 1) / CHUNK_ROWS
}

/// A rank's part of a row-parallel product whose other part is on its way
/// (`_w4a8_pending`). One of the norms below adds the two; every row must go
/// through one before its slot is used again.
#[derive(Debug)]
pub struct SentProduct {
    /// FP16 `[rows, hidden]`.
    pub part: Tensor,
    received: i64,
    flags: i64,
    sequence: i64,
}

/// The weights and the constant of a norm, `(1 + weight) * x / rms(x)`.
#[derive(Debug, Clone, Copy)]
pub struct Norm<'a> {
    pub weight: &'a Tensor,
    pub eps: f64,
}

impl SentProduct {
    /// The rows from `start` on as the norms take them: this rank's, `len` of
    /// them, the address of the peer's and the number of their first chunk.
    fn rows(&self, start: i64, len: i64) -> Result<(Tensor, i64, i64)> {
        let (rows, columns) = matrix(&self.part)?;
        if start < 0 || start % CHUNK_ROWS != 0 || len < 1 || start + len > rows {
            return Err(Error::new(format!(
                "rows {start}..{} of a product of {rows}",
                start + len
            )));
        }
        let own = single_tensor(
            "aten::narrow",
            narrow()?.call(&[
                Arg::Tensor(&self.part),
                Arg::Int(0),
                Arg::Int(start),
                Arg::Int(len),
            ])?,
        )?;
        let bytes = start * columns * DType::F16.size_in_bytes() as i64;
        let sequence = self.sequence + start / CHUNK_ROWS;
        Ok((own, self.received + bytes, sequence))
    }

    /// `fused_post_attn_norm_quant` for the rows from `start` on, as many as
    /// `hidden` has: the sum over the ranks through the norm `behind`, plus
    /// `hidden`, goes into `residual`, and that through the norm `front` is
    /// quantized.
    pub fn norms(
        &self,
        start: i64,
        hidden: &Tensor,
        behind: Norm<'_>,
        front: Norm<'_>,
        residual: &Tensor,
    ) -> Result<QuantizedRows> {
        let (len, columns) = matrix(hidden)?;
        let (own, received, sequence) = self.rows(start, len)?;
        let out = ops()?.sum_norm_quantize.call(&[
            Arg::Tensor(&own),
            Arg::Int(received),
            Arg::Tensor(hidden),
            Arg::Tensor(behind.weight),
            Arg::Tensor(front.weight),
            Arg::Tensor(residual),
            Arg::Int(self.flags),
            Arg::Int(sequence),
            Arg::Int(CHUNK_ROWS),
            Arg::Double(behind.eps),
            Arg::Double(front.eps),
        ])?;
        QuantizedRows::from_values("w4a8_sum_norm_quantize", out, len, columns)
    }

    /// `fused_norm_residual`: the sum over the ranks of all rows through
    /// `norm`, plus `residual`, goes into `out`.
    pub fn norm(&self, residual: &Tensor, norm: Norm<'_>, out: &Tensor) -> Result<()> {
        let (len, _) = matrix(residual)?;
        if len != matrix(&self.part)?.0 {
            return Err(Error::new(format!("a residual of {len} rows")));
        }
        ops()?.sum_norm.call(&[
            Arg::Tensor(&self.part),
            Arg::Int(self.received),
            Arg::Tensor(residual),
            Arg::Tensor(norm.weight),
            Arg::Tensor(out),
            Arg::Int(self.flags),
            Arg::Int(self.sequence),
            Arg::Int(CHUNK_ROWS),
            Arg::Double(norm.eps),
        ])?;
        Ok(())
    }
}

fn narrow() -> Result<&'static Operator> {
    static NARROW: OnceLock<Operator> = OnceLock::new();
    if let Some(op) = NARROW.get() {
        return Ok(op);
    }
    let op = Operator::find("aten::narrow", "")?;
    Ok(NARROW.get_or_init(|| op))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_in_chunks_has_a_slot_for_every_product() {
        let start = Place {
            slot: 7,
            flags: 1,
            sequence: 33,
        };
        // The attention with 2,048 rows, then eight chunks of 256.
        let mut place = start;
        let mut slots = vec![place.slot];
        place = place.after(chunks(2048));
        for _ in 0..8 {
            slots.push(place.slot);
            place = place.after(chunks(256));
        }
        slots.sort_unstable();
        assert_eq!(slots, (0..SLOTS).collect::<Vec<_>>());
        assert_eq!(place.slot, start.slot);
        assert_eq!((place.flags, place.sequence), (1, 33 + 32));
    }

    #[test]
    fn chunks_cover_all_rows() {
        assert_eq!([1, 128, 129, 2048].map(chunks), [1, 1, 2, 16]);
    }
}

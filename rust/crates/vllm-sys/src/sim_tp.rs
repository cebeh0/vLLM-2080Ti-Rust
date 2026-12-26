// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Host collectives of a simulated TP group, for tests only (feature
//! `sim-tp`; Phase 4, decision 3 of `docs/rust-port/PLAN-PHASE4.md`).
//!
//! TP4 needs four GPUs; the test host has two. NCCL refuses two ranks of one
//! communicator on one GPU, so a simulated TP4 runs its TP group without
//! NCCL: every rank copies its tensor to the host, the ranks exchange the
//! bytes over their [`ProcessGroup`] links, and every rank copies all parts
//! back to its device.
//!
//! - All-gather: the parts in rank order, the same bytes NCCL gives.
//! - All-reduce: the sum `((x0 + x1) + x2) + ...` in rank order with
//!   `aten::add` (fp32 arithmetic, rounded to the dtype after every add).
//!   NCCL's order depends on its algorithm, so with more than two ranks the
//!   result differs in the last bits. With two ranks both round the exact
//!   sum `x0 + x1` once.
//!
//! Plan section 4.4 speaks of device copies. Host copies keep the tool small
//! and need no peer mappings between processes; speed does not matter for
//! the smoke test it serves.

use std::sync::OnceLock;

use crate::error::Result;
use crate::group::ProcessGroup;
use crate::op::{Arg, Operator};
use crate::tensor::{Device, Tensor};

fn add_op() -> Result<&'static Operator> {
    static ADD: OnceLock<Operator> = OnceLock::new();
    if let Some(op) = ADD.get() {
        return Ok(op);
    }
    let op = Operator::find("aten::add", "Tensor")?;
    Ok(ADD.get_or_init(|| op))
}

/// The host side of one rank of a simulated TP group.
#[derive(Debug)]
pub(crate) struct HostCollectives {
    group: ProcessGroup,
    device: i32,
}

impl HostCollectives {
    pub(crate) fn new(group: &ProcessGroup, device: i32) -> Result<Self> {
        Ok(Self {
            group: group.try_clone()?,
            device,
        })
    }

    /// Every rank's bytes of `input` (row-major), in rank order.
    fn exchange(&self, input: &Tensor) -> Result<Vec<Vec<u8>>> {
        self.group.all_gather(&input.to_bytes()?)
    }

    /// The sum over the ranks in rank order, in a new tensor on this rank's
    /// device.
    pub(crate) fn all_reduce(&self, input: &Tensor) -> Result<Tensor> {
        let (sizes, dtype) = (input.sizes()?, input.dtype()?);
        let device = Device::Cuda(self.device);
        let parts = self.exchange(input)?;
        let mut parts = parts.iter();
        let first = parts
            .next()
            .ok_or_else(|| crate::error::Error::new("empty group"))?;
        let mut sum = Tensor::from_bytes(first, &sizes, dtype, device)?;
        for part in parts {
            let other = Tensor::from_bytes(part, &sizes, dtype, device)?;
            sum = crate::dist::single_tensor(
                "aten::add.Tensor",
                add_op()?.call(&[Arg::Tensor(&sum), Arg::Tensor(&other), Arg::Int(1)])?,
            )?;
        }
        Ok(sum)
    }

    /// This rank's share of the rows of [`Self::all_reduce`]: what
    /// `ncclReduceScatter` writes.
    pub(crate) fn reduce_scatter_dim0(&self, input: &Tensor) -> Result<Tensor> {
        let mut sizes = input.sizes()?;
        let world = self.group.world_size();
        let rows = sizes.first().copied().unwrap_or(0);
        let shares = i64::try_from(world).unwrap_or(0);
        if shares == 0 || rows % shares != 0 {
            return Err(crate::error::Error::new(format!(
                "reduce_scatter of {sizes:?} over {world} ranks"
            )));
        }
        sizes[0] = rows / shares;
        let sum = self.all_reduce(input)?.to_bytes()?;
        let share = sum.len() / world;
        let start = share * self.group.rank();
        Tensor::from_bytes(
            &sum[start..start + share],
            &sizes,
            input.dtype()?,
            Device::Cuda(self.device),
        )
    }

    /// The ranks' parts of `input` (contiguous) stacked along dimension 0
    /// into a new tensor of `output_size` on this rank's device: what
    /// `ncclAllGather` writes.
    pub(crate) fn gather_dim0(&self, input: &Tensor, output_size: &[i64]) -> Result<Tensor> {
        let bytes = self.exchange(input)?.concat();
        Tensor::from_bytes(
            &bytes,
            output_size,
            input.dtype()?,
            Device::Cuda(self.device),
        )
    }
}

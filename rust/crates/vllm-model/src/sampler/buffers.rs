// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The per-request-slot buffers of the sampler (`v1/worker/gpu/
//! buffer_utils.py`). The reference keeps the small ones in pinned host
//! memory the kernels read through UVA; the port keeps them on the device.
//! The kernels see the same values either way.

use vllm_sys::{Device, Element, Error, Result, Tensor};

use crate::ops;

/// `UvaBackedTensor`: one value per request slot, written on the host and
/// copied to the device by [`SlotValues::upload`] (`copy_to_uva`).
#[derive(Debug)]
pub struct SlotValues<T: Element> {
    pub host: Vec<T>,
    device: Device,
    gpu: Tensor,
}

impl<T: Element> SlotValues<T> {
    /// `slots` values of `fill`, uploaded.
    pub fn new(slots: usize, fill: T, device: Device) -> Result<Self> {
        let host = vec![fill; slots];
        let gpu = Tensor::from_slice(&host, &[len_i64(slots)?], device)?;
        Ok(Self { host, device, gpu })
    }

    /// `copy_to_uva()`: a fresh device copy of the host values, so that
    /// kernels queued before still read the previous one.
    pub fn upload(&mut self) -> Result<()> {
        self.gpu = Tensor::from_slice(&self.host, &[len_i64(self.host.len())?], self.device)?;
        Ok(())
    }

    /// The device copy (`.gpu`).
    pub fn gpu(&self) -> &Tensor {
        &self.gpu
    }
}

/// `StagedWriteTensor` of shape `[slots, width]`: a zeroed device tensor
/// whose rows are written by staged writes, applied in order by
/// [`SlotRows::apply`] (`apply_write`).
#[derive(Debug)]
pub struct SlotRows<T: Element> {
    width: i64,
    gpu: Tensor,
    staged: Vec<(i64, i64, Vec<T>)>,
}

impl<T: Element> SlotRows<T> {
    pub fn new(slots: usize, width: usize, device: Device) -> Result<Self> {
        let width = len_i64(width)?;
        let gpu = ops::full(&[len_i64(slots)?, width], 0.0, T::DTYPE, device)?;
        Ok(Self {
            width,
            gpu,
            staged: Vec::new(),
        })
    }

    /// `stage_write(row, start, values)`.
    pub fn stage(&mut self, row: usize, start: usize, values: Vec<T>) -> Result<()> {
        let row = len_i64(row)?;
        let start = len_i64(start)?;
        if start + len_i64(values.len())? > self.width {
            return Err(Error::new(format!(
                "{} values from column {start} exceed the width {}",
                values.len(),
                self.width
            )));
        }
        self.staged.push((row, start, values));
        Ok(())
    }

    /// `apply_write()`.
    pub fn apply(&mut self) -> Result<()> {
        for (row, start, values) in self.staged.drain(..) {
            if values.is_empty() {
                continue;
            }
            let n = len_i64(values.len())?;
            let src = Tensor::from_slice(&values, &[n], self.gpu.device()?)?;
            let dst = ops::narrow(&ops::select(&self.gpu, 0, row)?, 0, start, n)?;
            ops::copy_(&dst, &src, false)?;
        }
        Ok(())
    }

    pub fn gpu(&self) -> &Tensor {
        &self.gpu
    }
}

pub fn len_i64(n: usize) -> Result<i64> {
    i64::try_from(n).map_err(|_| Error::new(format!("length {n} out of range")))
}

/// `async_tensor_h2d(values, dtype=int64)`.
pub fn int64_tensor(values: &[i64], device: Device) -> Result<Tensor> {
    Tensor::from_slice(values, &[len_i64(values.len())?], device)
}

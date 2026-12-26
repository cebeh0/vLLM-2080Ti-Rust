// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Buffers on the GPU for what a step brings along: its tokens, block tables,
//! state slots and the rest of the metadata the host computes.
//!
//! A CUDA graph keeps the addresses its kernels read. So what a step gives
//! the forward must lie where the step before had it, as the persistent
//! buffers of the reference do (`InputBuffers` of the model runner, the
//! buffers of the metadata builders). The next step overwrites them; the copy
//! takes its place behind the kernels that still read the old values.

use vllm_sys::{DType, Device, Element, Error, Result, Tensor};

use crate::ops;

/// A buffer whose first elements every step writes anew.
#[derive(Debug)]
pub struct StepBuffer {
    /// 1-D.
    all: Tensor,
}

impl StepBuffer {
    /// Room for `len` elements, zeros at first.
    pub fn new(len: i64, dtype: DType, device: Device) -> Result<Self> {
        Ok(Self {
            all: ops::full(&[len], 0.0, dtype, device)?,
        })
    }

    /// The first elements as a contiguous tensor of `sizes`, with what the
    /// last step wrote there.
    pub fn front(&self, sizes: &[i64]) -> Result<Tensor> {
        let room = self.all.numel()?;
        let len = (sizes.iter()).try_fold(1i64, |len, &size| {
            (size >= 0).then_some(size).and_then(|s| len.checked_mul(s))
        });
        match len {
            Some(len) if len <= room => ops::view(&ops::narrow(&self.all, 0, 0, len)?, sizes),
            _ => Err(Error::new(format!(
                "{sizes:?} in a buffer of {room} elements"
            ))),
        }
    }

    /// Writes `data` over the first elements and returns them as a contiguous
    /// tensor of `sizes`. The host does not wait for the copy
    /// ([`Tensor::write`]).
    pub fn put<T: Element>(&self, data: &[T], sizes: &[i64]) -> Result<Tensor> {
        let view = self.front(sizes)?;
        view.write(data)?;
        Ok(view)
    }

    /// [`StepBuffer::put`] for a buffer of any dtype, from the bytes of the
    /// elements.
    pub fn put_bytes(&self, bytes: &[u8], sizes: &[i64]) -> Result<Tensor> {
        let view = self.front(sizes)?;
        view.write_bytes(bytes)?;
        Ok(view)
    }

    /// [`StepBuffer::put_bytes`] of bytes that `fill` computes in place
    /// ([`Tensor::write_with`]).
    pub fn put_with(
        &self,
        sizes: &[i64],
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<Tensor> {
        let view = self.front(sizes)?;
        view.write_with(fill)?;
        Ok(view)
    }

    /// [`StepBuffer::put`] of values that a kernel computed.
    pub fn put_tensor(&self, values: &Tensor) -> Result<Tensor> {
        let view = self.front(&values.sizes()?)?;
        ops::copy_(&view, values, true)?;
        Ok(view)
    }
}

/// What a CUDA graph of a forward keeps of the step it was captured in: where
/// each tensor the step brings along lies, in which shape, and the numbers
/// the host puts into the kernels' arguments and grids. A replay is right only
/// for a step with the same ones.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepSignature {
    tensors: Vec<TensorPlace>,
    numbers: Vec<(&'static str, i64)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorPlace {
    name: &'static str,
    address: u64,
    dtype: DType,
    sizes: Vec<i64>,
    strides: Vec<i64>,
}

impl StepSignature {
    pub(crate) fn tensor(&mut self, name: &'static str, tensor: &Tensor) -> Result<()> {
        self.tensors.push(TensorPlace {
            name,
            address: tensor.data_ptr()?,
            dtype: tensor.dtype()?,
            sizes: tensor.sizes()?,
            strides: tensor.strides()?,
        });
        Ok(())
    }

    pub(crate) fn number(&mut self, name: &'static str, value: i64) {
        self.numbers.push((name, value));
    }

    /// How many tensors the step brings along.
    pub fn num_tensors(&self) -> usize {
        self.tensors.len()
    }

    /// What differs from `other`, by name; empty if a graph of one step may
    /// run the other.
    pub fn differences(&self, other: &Self) -> Vec<String> {
        let mut out = Vec::new();
        for (a, b) in self.tensors.iter().zip(&other.tensors) {
            if a != b {
                out.push(format!("{a:?} is not {b:?}"));
            }
        }
        for (a, b) in self.numbers.iter().zip(&other.numbers) {
            if a != b {
                out.push(format!("{a:?} is not {b:?}"));
            }
        }
        let counts = |s: &Self| (s.tensors.len(), s.numbers.len());
        if counts(self) != counts(other) {
            out.push(format!(
                "{:?} tensors and numbers, not {:?}",
                counts(self),
                counts(other)
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_step_finds_its_values_at_the_same_address() {
        let buffer = StepBuffer::new(8, DType::I32, Device::Cpu).unwrap();
        let first = buffer.put(&[1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
        assert_eq!(first.sizes().unwrap(), [2, 3]);
        assert_eq!(first.strides().unwrap(), [3, 1]);
        assert_eq!(first.to_vec::<i32>().unwrap(), [1, 2, 3, 4, 5, 6]);
        let second = buffer.put(&[7, 8], &[2, 1]).unwrap();
        assert_eq!(second.data_ptr().unwrap(), first.data_ptr().unwrap());
        // The old view shows the new values: a step must not keep one.
        assert_eq!(first.to_vec::<i32>().unwrap(), [7, 8, 3, 4, 5, 6]);
        let values = Tensor::from_slice(&[9, 10, 11], &[3], Device::Cpu).unwrap();
        let third = buffer.put_tensor(&values).unwrap();
        assert_eq!(third.data_ptr().unwrap(), first.data_ptr().unwrap());
        assert_eq!(third.to_vec::<i32>().unwrap(), [9, 10, 11]);
    }

    #[test]
    fn a_signature_tells_steps_apart_that_a_graph_cannot_share() {
        let buffer = StepBuffer::new(16, DType::I32, Device::Cpu).unwrap();
        let sign = |values: &[i32], sizes: &[i64], number| {
            let mut signature = StepSignature::default();
            let tensor = buffer.put(values, sizes).unwrap();
            signature.tensor("slots", &tensor).unwrap();
            signature.number("tokens", number);
            signature
        };
        let first = sign(&[1, 2, 3, 4], &[2, 2], 8);
        assert_eq!(first.num_tensors(), 1);
        // Other values in the same place.
        assert!(first
            .differences(&sign(&[5, 6, 7, 8], &[2, 2], 8))
            .is_empty());
        for other in [
            sign(&[1, 2, 3, 4], &[4], 8),
            sign(&[1, 2, 3, 4], &[2, 2], 16),
            StepSignature::default(),
        ] {
            assert!(!first.differences(&other).is_empty(), "{other:?}");
        }
        let elsewhere = StepBuffer::new(16, DType::I32, Device::Cpu).unwrap();
        let mut moved = StepSignature::default();
        let tensor = elsewhere.put(&[1i32, 2, 3, 4], &[2, 2]).unwrap();
        moved.tensor("slots", &tensor).unwrap();
        moved.number("tokens", 8);
        assert_eq!(first.differences(&moved).len(), 1);
        // The first two columns of four: the same place and sizes, but
        // another stride, which is part of the kernels' specialization.
        let wide = buffer.front(&[2, 4]).unwrap();
        let mut strided = StepSignature::default();
        let columns = ops::narrow(&wide, 1, 0, 2).unwrap();
        strided.tensor("slots", &columns).unwrap();
        strided.number("tokens", 8);
        assert_eq!(first.differences(&strided).len(), 1);
    }

    #[test]
    fn a_buffer_takes_what_fits_and_only_values_of_its_type() {
        let buffer = StepBuffer::new(8, DType::I32, Device::Cpu).unwrap();
        assert!(buffer.front(&[8]).is_ok());
        assert!(buffer.front(&[0, 3]).is_ok());
        for sizes in [&[9][..], &[3, 3], &[-1], &[-1, -1], &[i64::MAX, 2]] {
            assert!(buffer.front(sizes).is_err(), "{sizes:?}");
        }
        assert!(buffer.put(&[1i32, 2, 3], &[4]).is_err());
        assert!(buffer.put(&[1i64, 2], &[2]).is_err());
    }
}

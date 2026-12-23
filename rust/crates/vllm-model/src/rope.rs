// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The 3D M-RoPE positions of a step (`RopeState` in
//! `v1/worker/gpu/mm/rope.py`, `_get_mrope_input_positions` in
//! `model_executor/models/qwen3_vl.py`).
//!
//! Each token has a position in time, down and across. A token of text has
//! the same one in all three, one more than the largest before it. The
//! embeddings of an image all have the same time, and down and across they
//! have their place in the image; the text after it goes on after the largest
//! of these.
//!
//! The reference computes the positions of the whole prompt on the host, keeps
//! them with the request, and a kernel copies those of the step into a buffer
//! on the GPU; past the prompt it counts on from the last one. The port keeps
//! only where text and images start, and fills the buffer from the host.

use vllm_sys::{Device, Error, Result, Tensor};

use crate::ops;

/// Time, down and across.
const DIMS: usize = 3;

/// The embeddings of an image in the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImagePlace {
    /// The token of the first of them.
    pub offset: i64,
    /// How many there are down and across.
    pub height: i64,
    pub width: i64,
}

/// A run of tokens: text, or an image `width` embeddings wide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Segment {
    /// Its first token, and
    start: i64,
    /// the position of that.
    position: i64,
    width: Option<i64>,
}

/// The positions of a request's tokens, however many it gets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestPositions {
    /// The last one is text without end.
    segments: Vec<Segment>,
}

impl RequestPositions {
    /// A prompt without images.
    pub fn text() -> Self {
        Self {
            segments: vec![Segment {
                start: 0,
                position: 0,
                width: None,
            }],
        }
    }

    /// A prompt with `images`, sorted by place.
    pub fn new(images: &[ImagePlace]) -> Result<Self> {
        let Self { mut segments } = Self::text();
        // Where the text after the last image starts, and its position.
        let (mut start, mut position) = (0, 0);
        for image in images {
            let ImagePlace {
                offset,
                height,
                width,
            } = *image;
            if offset < start || height <= 0 || width <= 0 {
                return Err(Error::new(format!("{image:?} after {start} tokens")));
            }
            position += offset - start;
            if offset == start {
                // No text in front of it.
                segments.pop();
            }
            segments.push(Segment {
                start: offset,
                position,
                width: Some(width),
            });
            start = offset + height * width;
            position += height.max(width);
            segments.push(Segment {
                start,
                position,
                width: None,
            });
        }
        Ok(Self { segments })
    }

    /// The position of token `at`.
    fn of(segment: &Segment, at: i64) -> [i64; DIMS] {
        let (n, first) = (at - segment.start, segment.position);
        match segment.width {
            None => [first + n; DIMS],
            Some(width) => [first, first + n / width, first + n % width],
        }
    }

    /// Appends the positions of the tokens `first..first + len` to the
    /// step's.
    pub fn extend(&self, first: i64, len: i64, positions: &mut StepPositions) {
        let mut segment = (self.segments).partition_point(|segment| segment.start <= first);
        segment = segment.saturating_sub(1);
        for at in first..first + len {
            while self
                .segments
                .get(segment + 1)
                .is_some_and(|next| next.start <= at)
            {
                segment += 1;
            }
            let position = Self::of(&self.segments[segment], at);
            for (row, value) in positions.rows.iter_mut().zip(position) {
                row.push(value);
            }
        }
    }
}

/// The positions of the tokens of a step: a row for each dimension.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepPositions {
    rows: [Vec<i64>; DIMS],
}

impl StepPositions {
    /// The rows: time, down and across.
    pub fn rows(&self) -> &[Vec<i64>; DIMS] {
        &self.rows
    }

    /// The positions as the model sees them: the int64 `[3, n]` view of
    /// `RopeState.positions` (`[3, max_num_tokens + 1]`). The view's row
    /// stride is part of the kernels' specialization.
    pub fn to_tensor(&self, max_num_tokens: i64, device: Device) -> Result<Tensor> {
        let num_tokens = self.rows[0].len() as i64;
        if num_tokens <= 0 || num_tokens > max_num_tokens {
            return Err(Error::new(format!(
                "{num_tokens} positions in a buffer of {max_num_tokens}"
            )));
        }
        let columns = max_num_tokens + 1;
        let mut buffer = vec![0i64; DIMS * columns as usize];
        for (to, from) in buffer.chunks_mut(columns as usize).zip(&self.rows) {
            to[..from.len()].copy_from_slice(from);
        }
        let buffer = Tensor::from_slice(&buffer, &[DIMS as i64, columns], device)?;
        ops::slice(&buffer, 1, Some(0), Some(num_tokens))
    }
}

/// The positions of a step of one request of text alone.
pub fn text_rope_positions(
    first: i64,
    num_tokens: i64,
    max_num_tokens: i64,
    device: Device,
) -> Result<Tensor> {
    let mut positions = StepPositions::default();
    RequestPositions::text().extend(first, num_tokens, &mut positions);
    positions.to_tensor(max_num_tokens, device)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(request: &RequestPositions, first: i64, len: i64) -> [Vec<i64>; 3] {
        let mut step = StepPositions::default();
        request.extend(first, len, &mut step);
        step.rows
    }

    #[test]
    fn text_goes_on_after_the_largest_position_of_an_image() {
        let image = |offset, height, width| ImagePlace {
            offset,
            height,
            width,
        };
        let request = RequestPositions::new(&[image(2, 2, 3), image(8, 1, 2)]).unwrap();
        let all = rows(&request, 0, 12);
        assert_eq!(all[0], [0, 1, 2, 2, 2, 2, 2, 2, 5, 5, 7, 8]);
        assert_eq!(all[1], [0, 1, 2, 2, 2, 3, 3, 3, 5, 5, 7, 8]);
        assert_eq!(all[2], [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7, 8]);
        // Any part of it is the same.
        for first in 0..12 {
            for len in 0..12 - first {
                let part = rows(&request, first, len);
                for (part, all) in part.iter().zip(&all) {
                    assert_eq!(part[..], all[first as usize..(first + len) as usize]);
                }
            }
        }
        assert_eq!(rows(&request, 1000, 1), [[997], [997], [997]]);
        assert_eq!(
            rows(&RequestPositions::text(), 5, 2),
            [[5, 6], [5, 6], [5, 6]]
        );
        assert!(RequestPositions::new(&[image(2, 2, 3), image(7, 1, 1)]).is_err());
        assert!(RequestPositions::new(&[image(0, 0, 3)]).is_err());
    }

    #[test]
    fn a_step_has_positions_for_as_many_tokens_as_the_buffer() {
        let tensor = |tokens| {
            let mut step = StepPositions::default();
            RequestPositions::text().extend(3, tokens, &mut step);
            step.to_tensor(4, Device::Cpu)
        };
        for tokens in [1, 4] {
            let tensor = tensor(tokens).unwrap();
            assert_eq!(tensor.sizes().unwrap(), [3, tokens]);
            assert_eq!(tensor.strides().unwrap(), [5, 1]);
        }
        for tokens in [0, 5, 6] {
            assert!(tensor(tokens).is_err(), "{tokens}");
        }
    }
}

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
//!
//! With drafts a prefill step may run past the prompt: the scheduler fills a
//! single open token up with placeholders. The reference then reads on in the
//! buffer of prompt positions, a row per slot that nothing clears, and gets
//! what an earlier, longer prompt left there ([`SlotPositions`]).

use vllm_sys::{Arg, DType, Device, Error, Result, Tensor};

use crate::ops;

/// Time, down and across.
const DIMS: usize = 3;

/// `_C::rotary_embedding` in place, on `[tokens, heads * head_dim]` rows of
/// `query` and, if given, `key`.
pub fn rotary_embedding(
    positions: &Tensor,
    query: &Tensor,
    key: Option<&Tensor>,
    head_dim: i64,
    cos_sin: &Tensor,
) -> Result<()> {
    ops::call_void(
        "_C::rotary_embedding",
        "",
        &[
            Arg::Tensor(positions),
            Arg::Tensor(query),
            key.map_or(Arg::None, Arg::Tensor),
            Arg::Int(head_dim),
            Arg::Tensor(cos_sin),
            Arg::Bool(true),  // NeoX style
            Arg::Int(0),      // rope_dim_offset
            Arg::Bool(false), // inverse
        ],
    )
}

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

/// A slot of `RopeState.prefill_positions`: the positions of the prompts
/// written there, each from its first token on over what was there before.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SlotPositions {
    /// The prompts that still show, with their lengths: the last written
    /// first, every other one longer than those before it. Behind the
    /// longest the row is 0.
    prompts: Vec<(i64, RequestPositions)>,
}

impl SlotPositions {
    /// `init_prefill_positions`: the positions of a request that takes the
    /// slot, `len` tokens long.
    pub fn write(&mut self, len: i64, positions: RequestPositions) {
        self.prompts.retain(|&(other, _)| other > len);
        self.prompts.insert(0, (len, positions));
    }

    /// Appends the positions of the tokens `first..first + len` of the
    /// slot's request to the step's (`_prepare_rope_positions_kernel`): from
    /// the slot's row while the request has tokens of its prompt to compute,
    /// also past them, and counted on from the last one after that.
    pub fn extend(&self, first: i64, len: i64, positions: &mut StepPositions) {
        let end = first + len;
        let mut at = first;
        for (prompt_len, prompt) in &self.prompts {
            let to = if at == first && first >= *prompt_len {
                end
            } else {
                end.min(*prompt_len)
            };
            if at < to {
                prompt.extend(at, to - at, positions);
                at = to;
            }
        }
        for row in &mut positions.rows {
            row.extend((at..end).map(|_| 0));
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
}

/// `RopeState.positions`: the buffer the model reads a step's positions from.
#[derive(Debug)]
pub struct RopeBuffer {
    /// int64 `[3, max_num_tokens + 1]`.
    positions: Tensor,
    max_num_tokens: i64,
}

impl RopeBuffer {
    pub fn new(max_num_tokens: i64, device: Device) -> Result<Self> {
        let sizes = [DIMS as i64, max_num_tokens + 1];
        Ok(Self {
            positions: ops::full(&sizes, 0.0, DType::I64, device)?,
            max_num_tokens,
        })
    }

    /// Writes the positions of a step and returns them as the model sees
    /// them: the int64 `[3, n]` view of the buffer. The view's row stride is
    /// part of the kernels' specialization.
    pub fn put(&self, step: &StepPositions) -> Result<Tensor> {
        let num_tokens = step.rows[0].len() as i64;
        if num_tokens <= 0 || num_tokens > self.max_num_tokens {
            return Err(Error::new(format!(
                "{num_tokens} positions in a buffer of {}",
                self.max_num_tokens
            )));
        }
        let view = self.front(num_tokens)?;
        for (dim, row) in (0..).zip(&step.rows) {
            ops::select(&view, 0, dim)?.write(row)?;
        }
        Ok(view)
    }

    /// The int64 `[3, rows]` view of the buffer, with what was written there.
    pub fn front(&self, rows: i64) -> Result<Tensor> {
        ops::narrow(&self.positions, 1, 0, rows)
    }

    /// The positions of a step of one request of text alone.
    pub fn put_text(&self, first: i64, num_tokens: i64) -> Result<Tensor> {
        let mut positions = StepPositions::default();
        RequestPositions::text().extend(first, num_tokens, &mut positions);
        self.put(&positions)
    }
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
    fn a_slot_keeps_the_positions_behind_a_shorter_prompt() {
        let read = |slot: &SlotPositions, first, len| {
            let mut step = StepPositions::default();
            slot.extend(first, len, &mut step);
            step.rows
        };
        let mut slot = SlotPositions::default();
        // One token and seven placeholders in a slot nothing wrote to yet.
        slot.write(1, RequestPositions::text());
        assert_eq!(read(&slot, 0, 8), [[0; 8], [0; 8], [0; 8]]);
        // Past the prompt it counts on.
        assert_eq!(read(&slot, 1, 3), [[1, 2, 3], [1, 2, 3], [1, 2, 3]]);
        // An image of 2 x 2 behind two tokens, then two tokens of text.
        let image = ImagePlace {
            offset: 2,
            height: 2,
            width: 2,
        };
        slot.write(8, RequestPositions::new(&[image]).unwrap());
        assert_eq!(read(&slot, 0, 8)[2], [0, 1, 2, 3, 2, 3, 4, 5]);
        slot.write(3, RequestPositions::text());
        slot.write(1, RequestPositions::text());
        // Token 0 is its own, 1 and 2 of the prompt before, then the image.
        let rows = read(&slot, 0, 10);
        assert_eq!(rows[0], [0, 1, 2, 2, 2, 2, 4, 5, 0, 0]);
        assert_eq!(rows[1], [0, 1, 2, 2, 3, 3, 4, 5, 0, 0]);
        assert_eq!(rows[2], [0, 1, 2, 3, 2, 3, 4, 5, 0, 0]);
        // The end of a prompt of five tokens hides the shorter ones.
        slot.write(5, RequestPositions::text());
        assert_eq!(slot.prompts.len(), 2);
        assert_eq!(read(&slot, 4, 8)[2], [4, 3, 4, 5, 0, 0, 0, 0]);
        assert_eq!(read(&slot, 5, 3)[2], [5, 6, 7]);
    }

    #[test]
    fn a_step_has_positions_for_as_many_tokens_as_the_buffer() {
        let buffer = RopeBuffer::new(4, Device::Cpu).unwrap();
        for tokens in [4, 1] {
            let tensor = buffer.put_text(3, tokens).unwrap();
            assert_eq!(tensor.sizes().unwrap(), [3, tokens]);
            assert_eq!(tensor.strides().unwrap(), [5, 1]);
            assert_eq!(
                tensor.data_ptr().unwrap(),
                buffer.positions.data_ptr().unwrap()
            );
            let row: Vec<i64> = (3..3 + tokens).collect();
            assert_eq!(tensor.to_vec::<i64>().unwrap(), row.repeat(3));
        }
        for tokens in [0, 5, 6] {
            assert!(buffer.put_text(3, tokens).is_err(), "{tokens}");
        }
    }
}

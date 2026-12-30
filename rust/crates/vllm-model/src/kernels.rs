// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Which GPU kernels of this port take the place of the original's (Phase 9,
//! `docs/rust-port/PLAN-KERNELS.md`). They round differently, so only a run
//! with none of them gives the original's numbers bit for bit.

use std::fmt;
use std::str::FromStr;

use vllm_sys::{Error, Result};

use crate::ModelFamily;

/// The new kernels in use. The server has all of them by default, since the
/// user accepted them on 2026-12-30; the tools that compare with the original
/// have none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NewKernels {
    /// `draft-attention`: the attention of a draft model that looks in both
    /// directions computes its window in 16 parts at the same time, as the
    /// original does for a causal draft.
    pub draft_attention: bool,
    /// `expert-block`: in decode steps of Qwen4 two kernels compute the shared
    /// expert and choose the routed ones, where the original has up to eleven.
    pub expert_block: bool,
    /// `hyper-connection`: in decode steps of Qwen4 two kernels mix the
    /// streams of a hyperconnection, where the original has up to six.
    pub hyper_connection: bool,
    /// `gated-delta-net`: in steps of Qwen4 that verify drafts one kernel does
    /// what comes before the recurrence of a gated delta net and one what
    /// comes after it, where the original has fourteen.
    pub gated_delta_net: bool,
    /// `sparse-attention`: in decode steps of Qwen4 one kernel does what comes
    /// between the projection of a sparse attention and the choice of its
    /// tokens, where the original has seventeen, and the attention to the
    /// chosen tokens reads the FP8 cache with the cards' matrix instruction.
    pub sparse_attention: bool,
    /// `decoder-layer`: in decode steps of Muse Glimmer six kernels do what a
    /// layer computes around the attention itself, where the original has up
    /// to eighteen.
    pub decoder_layer: bool,
}

impl NewKernels {
    pub const NONE: Self = Self {
        draft_attention: false,
        expert_block: false,
        hyper_connection: false,
        gated_delta_net: false,
        sparse_attention: false,
        decoder_layer: false,
    };
    pub const ALL: Self = Self {
        draft_attention: true,
        expert_block: true,
        hyper_connection: true,
        gated_delta_net: true,
        sparse_attention: true,
        decoder_layer: true,
    };
    const NAMES: [&'static str; 6] = [
        "draft-attention",
        "expert-block",
        "hyper-connection",
        "gated-delta-net",
        "sparse-attention",
        "decoder-layer",
    ];

    /// The switches in the order of [`Self::NAMES`].
    fn switches(&mut self) -> [&mut bool; 6] {
        [
            &mut self.draft_attention,
            &mut self.expert_block,
            &mut self.hyper_connection,
            &mut self.gated_delta_net,
            &mut self.sparse_attention,
            &mut self.decoder_layer,
        ]
    }

    /// Those that a model of this family can use.
    pub fn of(mut self, family: ModelFamily) -> Self {
        match family {
            ModelFamily::Qwen4 => self.decoder_layer = false,
            ModelFamily::Muse => {
                self = Self {
                    draft_attention: self.draft_attention,
                    decoder_layer: self.decoder_layer,
                    ..Self::NONE
                }
            }
        }
        self
    }

    /// Whether kernels of `rust/kernels/qwen4.cu` are among them.
    pub(crate) fn of_qwen4(&self) -> bool {
        (self.expert_block || self.hyper_connection)
            || (self.gated_delta_net || self.sparse_attention)
    }
}

impl FromStr for NewKernels {
    type Err = Error;

    /// `none`, `all` or names with commas between them.
    fn from_str(list: &str) -> Result<Self> {
        match list {
            "none" => return Ok(Self::NONE),
            "all" => return Ok(Self::ALL),
            _ => {}
        }
        let mut kernels = Self::NONE;
        for name in list.split(',') {
            let known = Self::NAMES.iter().position(|n| *n == name.trim());
            let Some(at) = known else {
                return Err(Error::new(format!(
                    "new kernels {name:?}: none, all or {}",
                    Self::ALL
                )));
            };
            *kernels.switches()[at] = true;
        }
        Ok(kernels)
    }
}

impl fmt::Display for NewKernels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut kernels = *self;
        let names: Vec<_> = (Self::NAMES.into_iter().zip(kernels.switches()))
            .filter_map(|(name, on)| on.then_some(name))
            .collect();
        match names.is_empty() {
            true => f.write_str("none"),
            false => f.write_str(&names.join(",")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_names_the_kernels() {
        for kernels in [NewKernels::NONE, NewKernels::ALL] {
            assert_eq!(kernels.to_string().parse::<NewKernels>().unwrap(), kernels);
        }
        assert_eq!("all".parse::<NewKernels>().unwrap(), NewKernels::ALL);
        let one: NewKernels = "expert-block".parse().unwrap();
        assert!(one.expert_block && !one.draft_attention && !one.hyper_connection);
        assert_eq!(one.to_string(), "expert-block");
        let of = |family| NewKernels::ALL.of(family).to_string();
        assert_eq!(of(ModelFamily::Muse), "draft-attention,decoder-layer");
        assert!(!of(ModelFamily::Qwen4).contains("decoder-layer"));
        for wrong in ["", "draft_attention", "none,draft-attention"] {
            assert!(wrong.parse::<NewKernels>().is_err(), "{wrong:?}");
        }
    }
}

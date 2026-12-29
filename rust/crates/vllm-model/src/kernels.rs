// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Which GPU kernels of this port take the place of the original's (Phase 9,
//! `docs/rust-port/PLAN-KERNELS.md`). They round differently, so only a run
//! with none of them gives the original's numbers bit for bit.

use std::fmt;
use std::str::FromStr;

use vllm_sys::{Error, Result};

/// The new kernels in use, by default none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NewKernels {
    /// `draft-attention`: the attention of a draft model that looks in both
    /// directions computes its window in 16 parts at the same time, as the
    /// original does for a causal draft.
    pub draft_attention: bool,
}

impl NewKernels {
    pub const NONE: Self = Self {
        draft_attention: false,
    };
    pub const ALL: Self = Self {
        draft_attention: true,
    };
    const DRAFT_ATTENTION: &'static str = "draft-attention";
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
            match name.trim() {
                Self::DRAFT_ATTENTION => kernels.draft_attention = true,
                other => {
                    return Err(Error::new(format!(
                        "new kernels {other:?}: none, all or {}",
                        Self::ALL
                    )))
                }
            }
        }
        Ok(kernels)
    }
}

impl fmt::Display for NewKernels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = [(self.draft_attention, Self::DRAFT_ATTENTION)];
        let names: Vec<_> = (names.iter())
            .filter_map(|&(on, name)| on.then_some(name))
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
        assert_eq!(NewKernels::default(), NewKernels::NONE);
        for wrong in ["", "draft_attention", "none,draft-attention"] {
            assert!(wrong.parse::<NewKernels>().is_err(), "{wrong:?}");
        }
    }
}

// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Muse Glimmer 1.5 30B, the port's second model family: its text model as
//! the reference runs it on two SM75 cards
//! (`vllm/model_executor/models/muse_glimmer.py` with the kernels of
//! `vllm_sm75_muse`).

pub mod attention;
pub mod config;
pub mod model;
pub mod weights;

pub use config::{MuseConfig, MuseLayerType};
pub use model::{MuseLayerCache, MuseModel, MuseStep};
pub use weights::{MuseWeightLoader, MuseWeights};

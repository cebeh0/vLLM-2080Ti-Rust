// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The launcher of the port. It takes the settings of the reference's
//! `launcher.sh` under their names, with the same precedence (option, then
//! environment, then profile, then default), and derives the command line of
//! `rustport-server` from them.
//!
//! Every setting of the reference is in [`keys::KEYS`]: it is used, it has
//! one value the port has anyway, or it is refused. None is dropped without
//! a word.

#![forbid(unsafe_code)]

pub mod cancel;
pub mod cards;
pub mod checkpoint;
pub mod container;
pub mod docker;
pub mod guided;
pub mod http;
pub mod keys;
pub mod launch;
pub mod options;
pub mod profile;
pub mod routes;
pub mod scales;
pub mod settings;
pub mod summary;
pub mod table;

pub use cards::Cards;
pub use options::Options;
pub use settings::Settings;

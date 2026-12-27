// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The sensors of the cards, from NVML (`libnvidia-ml.so.1`). The reference
//! has nothing like it; the status page of the server shows them.

use std::mem::MaybeUninit;

use crate::error::{check, Error, Result};
use crate::ffi;

/// NVML, initialized as long as this lives.
#[derive(Debug)]
pub struct Nvml(());

/// What a card says about itself; `None` where it does not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Card {
    pub name: String,
    /// Degrees Celsius.
    pub temperature: Option<u64>,
    /// Degrees Celsius at which the card slows down.
    pub slowdown_temperature: Option<u64>,
    /// Percent of the fan's full speed.
    pub fan: Option<u64>,
    pub power_milliwatts: Option<u64>,
    pub power_limit_milliwatts: Option<u64>,
    /// MHz.
    pub clock: Option<u64>,
    /// MHz.
    pub max_clock: Option<u64>,
    /// MHz.
    pub memory_clock: Option<u64>,
    /// Percent of the time in which a kernel ran.
    pub load: Option<u64>,
    pub memory_used_bytes: Option<u64>,
    pub memory_total_bytes: Option<u64>,
    /// What holds the clocks down, a sum of the constants of [`throttle`].
    pub throttle_reasons: Option<u64>,
}

/// `nvmlClocksThrottleReason*`.
pub mod throttle {
    pub const GPU_IDLE: u64 = 0x1;
    pub const CLOCKS_SETTING: u64 = 0x2;
    pub const POWER_CAP: u64 = 0x4;
    pub const HW_SLOWDOWN: u64 = 0x8;
    pub const SYNC_BOOST: u64 = 0x10;
    pub const SW_THERMAL: u64 = 0x20;
    pub const HW_THERMAL: u64 = 0x40;
    pub const HW_POWER_BRAKE: u64 = 0x80;
    pub const DISPLAY_CLOCK: u64 = 0x100;
}

impl Nvml {
    /// An error without a driver, as in a container that has no card.
    pub fn open() -> Result<Self> {
        // SAFETY: no arguments; the shim checks every status.
        check(unsafe { ffi::vs_nvml_open() })?;
        Ok(Self(()))
    }

    /// The card with this index as NVML counts them
    /// ([`crate::dist::physical_device_id`]).
    pub fn card(&self, physical: i32) -> Result<Card> {
        let mut card = MaybeUninit::<ffi::VsNvmlSensors>::uninit();
        // SAFETY: out points to writable memory for one card. NVML is
        // initialized as long as self lives.
        let status = unsafe { ffi::vs_nvml_card(physical, card.as_mut_ptr()) };
        check(status)?;
        // SAFETY: the shim has written the whole struct when it returns 0.
        let card = unsafe { card.assume_init() };
        let end = card.name.iter().position(|&b| b == 0);
        let name = &card.name[..end.unwrap_or(card.name.len())];
        let name = std::str::from_utf8(name)
            .map_err(|e| Error::new(format!("the name of card {physical}: {e}")))?;
        // -1 for what the card does not have.
        let known = |value: i64| u64::try_from(value).ok();
        Ok(Card {
            name: name.to_owned(),
            temperature: known(card.temperature),
            slowdown_temperature: known(card.slowdown_temperature),
            fan: known(card.fan),
            power_milliwatts: known(card.power),
            power_limit_milliwatts: known(card.power_limit),
            clock: known(card.clock),
            max_clock: known(card.max_clock),
            memory_clock: known(card.memory_clock),
            load: known(card.load),
            memory_used_bytes: known(card.memory_used),
            memory_total_bytes: known(card.memory_total),
            throttle_reasons: known(card.throttle_reasons),
        })
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        // SAFETY: ends the use of NVML that open began.
        let _ = unsafe { ffi::vs_nvml_close() };
    }
}

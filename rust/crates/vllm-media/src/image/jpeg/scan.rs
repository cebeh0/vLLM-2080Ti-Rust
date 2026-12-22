// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Which blocks a scan of a JPEG file consists of. Follows `jdinput.c` and
//! `jdcoefct.c` of libjpeg-turbo 3.2.0 (IJG license and BSD-3-Clause;
//! Thomas G. Lane, D. R. Commander and others).

use super::markers::{Frame, Markers, Selection, Step, Stop};
use super::plane::Plane;

/// One block of an MCU.
#[derive(Clone, Copy, Debug)]
pub(super) struct Slot {
    /// The component, counted within the scan.
    pub(super) component: usize,
    pub(super) dc_table: u8,
    pub(super) ac_table: u8,
    /// Index of the plane, and where the block is in the MCU.
    pub(super) plane: usize,
    pub(super) x: usize,
    pub(super) y: usize,
}

#[derive(Debug)]
pub(super) struct Scan {
    pub(super) progressive: bool,
    /// Coefficients and bits of a progressive scan.
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) high: u32,
    pub(super) low: u32,
    pub(super) restart_interval: u32,
    pub(super) slots: Vec<Slot>,
    /// Blocks of an MCU for each plane of the scan.
    pub(super) steps: Vec<(usize, usize)>,
    /// MCUs in a row, and rows of MCUs.
    pub(super) wide: usize,
    pub(super) high_mcus: usize,
    /// Rows of MCUs in a row of interleaved MCUs.
    pub(super) rows_per_group: usize,
}

impl Scan {
    /// `per_scan_setup` and the checks of the entropy decoders
    pub(super) fn new(
        frame: &Frame,
        markers: &Markers,
        planes: &[Plane],
        selection: &Selection,
    ) -> Step<Self> {
        let Selection {
            start,
            end,
            high,
            low,
            ..
        } = *selection;
        let single = selection.components.len() == 1;
        let mut slots = Vec::new();
        let mut steps = Vec::new();
        for (component, &plane) in selection.components.iter().enumerate() {
            let info = &frame.components[plane];
            let (wide, tall) = if single { (1, 1) } else { (info.h, info.v) };
            steps.push((wide, tall));
            for i in 0..wide * tall {
                slots.push(Slot {
                    component,
                    dc_table: info.dc_table,
                    ac_table: info.ac_table,
                    plane,
                    x: i % wide,
                    y: i / wide,
                });
            }
            // An MCU has room for 10 blocks.
            if slots.len() > 10 {
                return Err(Stop::Broken);
            }
        }
        if frame.progressive {
            let bad = if start == 0 {
                end != 0
            } else {
                start > end || end > 63 || !single
            };
            if bad || (high != 0 && low + 1 != high) || low > 13 {
                return Err(Stop::Broken);
            }
        }
        let first = &planes[selection.components[0]];
        let (wide, high_mcus, rows_per_group) = if single {
            let v = frame.components[selection.components[0]].v;
            (first.blocks_wide, first.blocks_high, v)
        } else {
            let (max_h, max_v) = frame.largest();
            let wide = frame.width.div_ceil(8 * max_h);
            (wide, frame.height.div_ceil(8 * max_v), 1)
        };
        Ok(Self {
            progressive: frame.progressive,
            start,
            end,
            high,
            low: if frame.progressive { low } else { 0 },
            restart_interval: markers.restart_interval,
            slots,
            steps,
            wide,
            high_mcus,
            rows_per_group,
        })
    }

    /// Where a block of the MCU at `x`, `y` is in its plane.
    pub(super) fn place(&self, slot: &Slot, x: usize, y: usize) -> (usize, usize) {
        let (wide, tall) = self.steps[slot.component];
        (x * wide + slot.x, y * tall + slot.y)
    }
}

// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! From coefficients to samples. Follows `jidctint.c`, `jidctint-avx2.asm`
//! and `jidctint-sse2.asm` of libjpeg-turbo 3.2.0 (IJG license and zlib
//! license; Thomas G. Lane, MIYASAKA Masaru, D. R. Commander and others).
//!
//! Coefficients of a broken or an odd file may exceed what the transform is
//! made for. The result is then that of the SIMD code, which the reference
//! runs: 16-bit sums wrap around, and what is stored is held in range.

type Row = [i16; 8];

const PASS1_BITS: u32 = 2;
const CONST_BITS: u32 = 13;

const F_0_298: i32 = 2446;
const F_0_390: i32 = 3196;
const F_0_541: i32 = 4433;
const F_0_765: i32 = 6270;
const F_0_899: i32 = 7373;
const F_1_175: i32 = 9633;
const F_1_501: i32 = 12299;
const F_1_847: i32 = 15137;
const F_1_961: i32 = 16069;
const F_2_053: i32 = 16819;
const F_2_562: i32 = 20995;
const F_3_072: i32 = 25172;

/// One pass over the columns.
fn pass<const SHIFT: u32>(rows: &[Row; 8]) -> [Row; 8] {
    let mut out = [[0; 8]; 8];
    for x in 0..8 {
        let at = |y: usize| i32::from(rows[y][x]);
        let sum = |a: usize, b: usize| i32::from(rows[a][x].wrapping_add(rows[b][x]));
        // even part
        let tmp3 = at(2) * (F_0_541 + F_0_765) + at(6) * F_0_541;
        let tmp2 = at(2) * F_0_541 + at(6) * (F_0_541 - F_1_847);
        let tmp0 = sum(0, 4) << CONST_BITS;
        let tmp1 = i32::from(rows[0][x].wrapping_sub(rows[4][x])) << CONST_BITS;
        let even = [
            tmp0.wrapping_add(tmp3),
            tmp1.wrapping_add(tmp2),
            tmp1.wrapping_sub(tmp2),
            tmp0.wrapping_sub(tmp3),
        ];
        // odd part
        let (z3, z4) = (sum(7, 3), sum(5, 1));
        let z5 = z3 * (F_1_175 - F_1_961) + z4 * F_1_175;
        let z6 = z3 * F_1_175 + z4 * (F_1_175 - F_0_390);
        let tmp0 = at(7) * (F_0_298 - F_0_899) - at(1) * F_0_899;
        let tmp1 = at(5) * (F_2_053 - F_2_562) - at(3) * F_2_562;
        let tmp2 = at(3) * (F_3_072 - F_2_562) - at(5) * F_2_562;
        let tmp3 = at(1) * (F_1_501 - F_0_899) - at(7) * F_0_899;
        let odd = [
            tmp3.wrapping_add(z6),
            tmp2.wrapping_add(z5),
            tmp1.wrapping_add(z6),
            tmp0.wrapping_add(z5),
        ];
        for y in 0..4 {
            let store = |v: i32| {
                let v = v.wrapping_add(1 << (SHIFT - 1)) >> SHIFT;
                v.clamp(i16::MIN.into(), i16::MAX.into()) as i16
            };
            out[y][x] = store(even[y].wrapping_add(odd[y]));
            out[7 - y][x] = store(even[y].wrapping_sub(odd[y]));
        }
    }
    out
}

fn transpose(rows: &[Row; 8]) -> [Row; 8] {
    let mut out = [[0; 8]; 8];
    for (y, row) in rows.iter().enumerate() {
        for (x, &value) in row.iter().enumerate() {
            out[x][y] = value;
        }
    }
    out
}

/// `jsimd_idct_islow`: 8 rows of 8 samples.
pub(super) fn inverse(block: &[i16; 64], quant: &[u16; 64]) -> [[u8; 8]; 8] {
    let mut rows = [[0i16; 8]; 8];
    for (i, (&value, &by)) in block.iter().zip(quant).enumerate() {
        rows[i / 8][i % 8] = value.wrapping_mul(by as i16);
    }
    let flat = block[8..].iter().all(|&value| value == 0);
    let columns = if flat {
        [rows[0].map(|value| value << PASS1_BITS); 8]
    } else {
        pass::<{ CONST_BITS - PASS1_BITS }>(&rows)
    };
    let out = transpose(&pass::<{ CONST_BITS + PASS1_BITS + 3 }>(&transpose(
        &columns,
    )));
    out.map(|row| row.map(|value| (value.clamp(-128, 127) + 128) as u8))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_blocks() {
        let mut block = [0; 64];
        let quant = [2; 64];
        assert_eq!(inverse(&block, &quant), [[128; 8]; 8]);
        block[0] = 40;
        assert_eq!(inverse(&block, &quant), [[138; 8]; 8]);
        block[0] = -1024;
        assert_eq!(inverse(&block, &quant), [[0; 8]; 8]);
        // 16 bits are not enough for the first pass.
        block[0] = 4096;
        assert_eq!(inverse(&block, &quant), [[0; 8]; 8]);
    }

    #[test]
    fn close_to_the_exact_transform() {
        use std::f64::consts::PI;
        let mut block = [0i16; 64];
        for (i, value) in block.iter_mut().enumerate() {
            *value = ((i * 37 + 11) % 41) as i16 - 20;
        }
        let scale = |u: usize| if u == 0 { 0.5f64.sqrt() } else { 1.0 };
        let wave = |x: usize, u: usize| ((2 * x + 1) as f64 * u as f64 * PI / 16.0).cos();
        let out = inverse(&block, &[3; 64]);
        for (y, row) in out.iter().enumerate() {
            for (x, &sample) in row.iter().enumerate() {
                let mut sum = 0.0;
                for (i, &value) in block.iter().enumerate() {
                    let (v, u) = (i / 8, i % 8);
                    sum += f64::from(value) * 3.0 * scale(u) * scale(v) * wave(x, u) * wave(y, v);
                }
                let exact = (sum / 4.0 + 128.0).clamp(0.0, 255.0);
                assert!((exact - f64::from(sample)).abs() < 1.1, "{x},{y}");
            }
        }
    }
}

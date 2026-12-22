// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The alpha of a lossy WebP picture. Follows `alpha_dec.c` and `filters.c`
//! of libwebp 1.6.0 (BSD 3-clause license, Copyright 2010 Google Inc.).

use super::lossless;

/// `ALPHInit` and `ALPHDecode`: one value for each pixel.
pub(super) fn plane(data: &[u8], width: usize, height: usize) -> Option<Vec<u8>> {
    let (&head, data) = data.split_first().filter(|(_, rest)| !rest.is_empty())?;
    let (method, filter) = (head & 3, head >> 2 & 3);
    // How the encoder prepared the values, and a part that is not in use.
    if head >> 4 & 3 > 1 || head >> 6 != 0 {
        return None;
    }
    let mut plane = match method {
        0 => data.get(..width * height)?.to_vec(),
        1 => lossless::plane(data, width, height)?,
        _ => return None,
    };
    unfilter(&mut plane, width, filter);
    Some(plane)
}

/// `WebPUnfilters`: each value is the difference to the one on the left, the
/// one above, or what both and the one between them suggest.
fn unfilter(plane: &mut [u8], width: usize, filter: u8) {
    if filter == 0 {
        return;
    }
    for x in 1..width {
        plane[x] = plane[x].wrapping_add(plane[x - 1]);
    }
    for row in (width..plane.len()).step_by(width) {
        // The first value of a row has nothing on its left.
        plane[row] = plane[row].wrapping_add(plane[row - width]);
        for at in row + 1..row + width {
            let (left, above, corner) = (plane[at - 1], plane[at - width], plane[at - width - 1]);
            let guess = match filter {
                1 => left,
                2 => above,
                _ => (i32::from(left) + i32::from(above) - i32::from(corner)).clamp(0, 255) as u8,
            };
            plane[at] = plane[at].wrapping_add(guess);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_values_and_filters() {
        let values = [10, 1, 1, 5, 1, 255];
        let with = |head: u8| plane(&[&[head], &values[..]].concat(), 3, 2);
        assert_eq!(with(0), Some(values.to_vec()));
        assert_eq!(with(1 << 2), Some(vec![10, 11, 12, 15, 16, 15]));
        assert_eq!(with(2 << 2), Some(vec![10, 11, 12, 15, 12, 11]));
        assert_eq!(with(3 << 2), Some(vec![10, 11, 12, 15, 17, 17]));
        // One value more than needed is fine, one less is not.
        assert!(plane(&[0; 8], 3, 2).is_some());
        assert_eq!(plane(&[0; 6], 3, 2), None);
        for head in [2, 3, 2 << 4, 1 << 6] {
            assert_eq!(with(head), None);
        }
    }
}

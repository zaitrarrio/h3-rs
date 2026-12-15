// SPDX-License-Identifier: AGPL-3.0-or-later
//! ComfyUI's `int8_tensorwise` + ConvRot weights (comfy_kitchen's eager
//! `dequantize_int8_convrot_weight`): `W = (q · scale_row) · H` per group of
//! `group` input columns, `H` ConvRot's normalised regular Hadamard
//! ([`h3_core::quant::regular_hadamard`]). DWD UltraFrame stores blocks
//! 46–49's `out_proj`, `fc1` and `fc2` this way.

use h3_core::{Error, Result, quant::regular_hadamard};

/// `x · H` for every `group`-wide slice of `row`, as a fast transform:
/// `H = H4^{⊗k} / √group` is applied one base-4 digit of the column index at
/// a time (O(group · log₄ group) per slice instead of O(group²)). Equal to
/// [`h3_core::quant::rotate_groups`] up to f32 summation order.
fn rotate_row(row: &mut [f32], group: usize) {
    const H4: [[f32; 4]; 4] = [
        [1.0, 1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0, 1.0],
    ];
    let norm = 1.0 / (group as f32).sqrt();
    for g in row.chunks_exact_mut(group) {
        let mut stride = 1;
        while stride < group {
            for base in 0..group {
                if (base / stride) % 4 != 0 {
                    continue;
                }
                let x = [
                    g[base],
                    g[base + stride],
                    g[base + 2 * stride],
                    g[base + 3 * stride],
                ];
                for j in 0..4 {
                    g[base + j * stride] =
                        x[0] * H4[0][j] + x[1] * H4[1][j] + x[2] * H4[2][j] + x[3] * H4[3][j];
                }
            }
            stride *= 4;
        }
        for v in g.iter_mut() {
            *v *= norm;
        }
    }
}

/// Dequantize `[rows, cols]` int8 codes with one f32 scale per row and, with
/// `rotation = Some(group)`, rotate them back to the original basis.
pub fn dequantize(
    q: &[i8],
    scale: &[f32],
    rows: usize,
    cols: usize,
    rotation: Option<usize>,
) -> Result<Vec<f32>> {
    if q.len() != rows * cols || scale.len() != rows {
        return Err(Error::Weights(format!(
            "int8 weight: {} codes and {} scales for [{rows}, {cols}]",
            q.len(),
            scale.len()
        )));
    }
    if let Some(g) = rotation
        && (regular_hadamard(g).is_none() || !cols.is_multiple_of(g))
    {
        return Err(Error::Weights(format!(
            "ConvRot group {g} must be a power of 4 dividing {cols} columns"
        )));
    }
    let mut w = vec![0f32; rows * cols];
    std::thread::scope(|sc| {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let per = rows.div_ceil(threads).max(1);
        for (i, chunk) in w.chunks_mut(per * cols).enumerate() {
            let (q, scale) = (&q[i * per * cols..], &scale[i * per..]);
            sc.spawn(move || {
                for (r, row) in chunk.chunks_exact_mut(cols).enumerate() {
                    let s = scale[r];
                    for (v, &c) in row.iter_mut().zip(&q[r * cols..(r + 1) * cols]) {
                        *v = c as f32 * s;
                    }
                    if let Some(g) = rotation {
                        rotate_row(row, g);
                    }
                }
            });
        }
    });
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use h3_core::quant::rotate_groups;

    #[test]
    fn fast_rotation_equals_the_dense_hadamard() {
        let (rows, cols, g) = (3, 512, 256);
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7919) % 255) as f32 / 127.0 - 1.0)
            .collect();
        let dense = rotate_groups(&x, cols, g, &regular_hadamard(g).unwrap());
        let mut fast = x.clone();
        for r in fast.chunks_exact_mut(cols) {
            rotate_row(r, g);
        }
        for (a, b) in fast.iter().zip(&dense) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        // Small groups too (16 = 4², 64 = 4³).
        for g in [4, 16, 64] {
            let dense = rotate_groups(&x, cols, g, &regular_hadamard(g).unwrap());
            let mut fast = x.clone();
            for r in fast.chunks_exact_mut(cols) {
                rotate_row(r, g);
            }
            for (a, b) in fast.iter().zip(&dense) {
                assert!((a - b).abs() < 1e-5, "group {g}: {a} vs {b}");
            }
        }
    }
}

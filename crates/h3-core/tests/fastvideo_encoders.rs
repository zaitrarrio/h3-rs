//! The FastH3 releases' quantized encoder / decoder formats against tiles of
//! the published files (`tests/fixtures/fastvideo-encoders`, cut by range
//! requests with `scripts/reference/cut_release_fixtures.py`):
//!
//! * the NVFP4 text encoder (FastH3-QAD-v2 a0dc05a `text_encoder/`, FastVideo's
//!   `convert_minimax_h3_text_encoder_nvfp4.py`): its codes and scales are
//!   FlashInfer's quantizer applied to MiniMax-H3's bf16 weights byte for
//!   byte (the scales 128×4-swizzled, the first column in the low nibble);
//! * the INT8 ConvRot LynnReal decoder (FastH3-Trim-8-Step 9edcb65): per-row
//!   int8 of the weight rotated by the normalised regular Hadamard (group
//!   256) along its input axis, QKV fused per head and the FFN's input
//!   stored `[gate | value]`. The quantizer is Kijai's and not published, so
//!   the check is numeric: unrotated, the rows are the f16 decoder's;
//! * the NVFP4 VAE decoders (FastH3-Omni-NVFP4-QAD f01e6a2): QAD-trained, so
//!   the check is the layout (swizzle, nibble order, alpha = 1 / global
//!   scale) against the teacher blocks they started from.

use h3_core::quant::{Nvfp4, nvfp4_block, regular_hadamard, rotate_groups};

fn fixture(name: &str) -> Vec<u8> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/fastvideo-encoders")
        .join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn bf16s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect()
}

fn f16s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect()
}

fn corr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (
        a.iter().map(|&x| x as f64).sum::<f64>() / n,
        b.iter().map(|&x| x as f64).sum::<f64>() / n,
    );
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64 - ma, y as f64 - mb);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa * bb).sqrt()
}

/// A 128-row, 64-column NVFP4 tile: the first scale tile of the stored
/// tensor (rows 0-127, groups 0-3), the packed bytes of the same region.
fn tile(stem: &str, first_high: bool, swizzled: bool) -> Nvfp4 {
    let (rows, cols) = (128, 64);
    let packed = fixture(&format!("{stem}.packed"));
    let scales = fixture(&format!("{stem}.scale"));
    let gsf = f32s(&fixture(&format!("{stem}.gsf.f32")))[0];
    if swizzled {
        Nvfp4::from_stored(&packed, &scales, 1.0 / gsf, rows, cols, first_high)
    } else {
        Nvfp4::from_unswizzled(&packed, &scales, 1.0 / gsf, rows, cols, first_high)
    }
}

#[test]
fn nvfp4_text_encoder_is_flashinfers_quantizer_of_the_bf16_weights() {
    for stem in ["te.l0.q_proj", "te.l0.down_proj"] {
        let bf = bf16s(&fixture(&format!("{stem}.bf16")));
        let gsf = f32s(&fixture(&format!("{stem}.gsf.f32")))[0];
        let q = tile(stem, false, true);
        let (mut scale_diff, mut code_diff) = (0, 0);
        for r in 0..128 {
            for g in 0..4 {
                let b = &bf[r * 64 + g * 16..][..16];
                let (s, codes) = nvfp4_block(b, gsf);
                scale_diff += usize::from(s != q.scales[r * 4 + g]);
                for (j, &c) in codes.iter().enumerate() {
                    // FlashInfer keeps the sign of a value that rounds to
                    // zero (code 8 = −0); `e2m1_code` writes +0.
                    let want = if c == 0 && b[j].is_sign_negative() {
                        8
                    } else {
                        c
                    };
                    code_diff += usize::from(want != q.code(r, g * 16 + j));
                }
            }
        }
        assert_eq!(
            (scale_diff, code_diff),
            (0, 0),
            "{stem}: scales / codes differ"
        );
        let c = corr(&q.dequantize(), &bf);
        assert!(c > 0.99, "{stem}: {c}");
        // The other layouts do not read as the weight.
        let row_major = corr(&tile(stem, false, false).dequantize(), &bf);
        let high_first = corr(&tile(stem, true, true).dequantize(), &bf);
        assert!(
            row_major < c - 0.03 && high_first < 0.5,
            "{stem}: row-major {row_major}, high nibble first {high_first}"
        );
    }
}

/// Rows of the INT8 ConvRot file, unrotated (`W = W_rot · H`, H symmetric
/// and orthogonal), against the f16 rows given in `f16`'s order.
fn int8_rows(stem: &str, rows: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let cols = 256;
    let q = fixture(&format!("{stem}.i8"));
    let sc = f32s(&fixture(&format!("{stem}.scale.f32")));
    let want = f16s(&fixture(&format!("{stem}.f16")));
    assert_eq!(
        (q.len(), sc.len(), want.len()),
        (rows * cols, rows, rows * cols)
    );
    let rot: Vec<f32> = q
        .iter()
        .enumerate()
        .map(|(i, &b)| b as i8 as f32 * sc[i / cols])
        .collect();
    let h = regular_hadamard(256).unwrap();
    (rotate_groups(&rot, cols, 256, &h), rot, want)
}

#[test]
fn int8_convrot_decoder_rows_unrotate_to_lynnreals() {
    let h = regular_hadamard(256).unwrap();
    // Symmetric and orthogonal: H · H = I.
    let hh = rotate_groups(&h, 256, 256, &h);
    for (i, v) in hh.iter().enumerate() {
        let want = if i / 256 == i % 256 { 1.0 } else { 0.0 };
        assert!((v - want).abs() < 1e-5, "H·H [{i}] = {v}");
    }
    let marker = fixture("vae-i8.b0.qkv.marker");
    let end = marker.iter().position(|&c| c == 0).unwrap_or(marker.len());
    let m = std::str::from_utf8(&marker[..end]).unwrap();
    assert!(
        m.contains("\"int8_tensorwise\"") && m.contains("\"convrot\": true") && m.contains("256"),
        "{m}"
    );
    // Block 0's fused QKV: stored rows 0-7 / 64-71 / 128-135 are head 0's
    // q / k / v, 192-199 head 1's q (to_q rows 64-71).
    // Block 3's ff.w1: stored rows 0-7 are the gate (diffusers rows
    // 8192-8199), 8192-8199 the value (diffusers rows 0-7).
    for (stem, rows) in [("vae-i8.b0.qkv", 32), ("vae-i8.b3.w1", 16)] {
        let (w, rot, want) = int8_rows(stem, rows);
        let c = corr(&w, &want);
        let c_rot = corr(&rot, &want);
        let err = w
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt()
            / want.iter().map(|b| b * b).sum::<f32>().sqrt();
        assert!(c > 0.9995 && err < 0.03, "{stem}: corr {c}, rel {err}");
        assert!(
            c_rot.abs() < 0.3,
            "{stem}: rotated rows read as the weight ({c_rot})"
        );
    }
}

#[test]
fn nvfp4_decoders_are_swizzled_low_nibble_first_tiles_of_their_teachers() {
    let base = f32s(&fixture("dec-nv36.b0.to_q.src.f32"));
    let lynn = f16s(&fixture("dec-nv8.b1.to_k.src.f16"));
    for (stem, src, min) in [
        ("dec-nv36.b0.to_q", &base, 0.98),
        ("dec-nv8.b1.to_k", &lynn, 0.85),
    ] {
        let c = corr(&tile(stem, false, true).dequantize(), src);
        let row_major = corr(&tile(stem, false, false).dequantize(), src);
        let high_first = corr(&tile(stem, true, true).dequantize(), src);
        assert!(c > min, "{stem}: {c}");
        assert!(
            row_major < c - 0.03 && high_first < 0.5,
            "{stem}: {c} vs row-major {row_major}, high first {high_first}"
        );
        // alpha = 1 / weight_global_sf = amax(w) / 2688: dequantized values
        // stay within the teacher's range.
        let q = tile(stem, false, true);
        let amax = q.dequantize().iter().fold(0f32, |m, v| m.max(v.abs()));
        let samax = src.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(
            amax < 2.0 * samax && amax > 0.3 * samax,
            "{stem}: {amax} vs {samax}"
        );
    }
}

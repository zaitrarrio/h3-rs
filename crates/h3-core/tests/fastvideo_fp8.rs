//! FastVideo's FP8 per-channel checkpoints, byte for byte: rows of
//! FastH3-Trim-8-Step-FP8 (0a358bc) and the same rows of the bf16
//! FastH3-Trim-8-Step (9edcb65) they were quantized from
//! (`tests/fixtures/fastvideo-fp8`, cut from the published shards by range
//! requests). `Fp8Row::quantize`, our transcription of FastVideo's
//! `convert_model_to_fp8`, must reproduce the stored codes and scales.

use h3_core::quant::Fp8Row;

fn fixture(name: &str) -> Vec<u8> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/fastvideo-fp8")
        .join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn check(stem: &str, rows: usize, cols: usize) {
    let bf: Vec<f32> = fixture(&format!("{stem}.bf16"))
        .chunks_exact(2)
        .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect();
    let codes = fixture(&format!("{stem}.e4m3"));
    let scales: Vec<f32> = fixture(&format!("{stem}.scale.f32"))
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(
        (bf.len(), codes.len(), scales.len()),
        (rows * cols, rows * cols, rows)
    );
    let q = Fp8Row::quantize(&bf, rows, cols);
    assert_eq!(q.scales, scales, "{stem}: scales");
    let bad = q.codes.iter().zip(&codes).filter(|(a, b)| a != b).count();
    assert_eq!(bad, 0, "{stem}: {bad} of {} codes differ", codes.len());
    // The stored form dequantizes within half an E4M3 step of the bf16 weight.
    let stored = Fp8Row {
        codes,
        scales,
        rows,
        cols,
    };
    let d = stored.dequantize();
    for r in 0..rows {
        let s = stored.scales[r];
        for c in 0..cols {
            let (w, v) = (bf[r * cols + c], d[r * cols + c]);
            assert!(
                (w - v).abs() <= w.abs() / 16.0 + s,
                "{stem} [{r},{c}]: {w} vs {v}"
            );
        }
    }
}

#[test]
fn trim_fp8_rows_are_fastvideos_quantizer_byte_for_byte() {
    check("b0.to_q.rows0-1", 2, 5376);
    check("b0.ff2.row100", 1, 14336);
}

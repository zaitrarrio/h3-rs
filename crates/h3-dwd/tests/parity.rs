// SPDX-License-Identifier: AGPL-3.0-or-later
//! DWD UltraFrame against its reference (`reference/make_fixtures.py`: the
//! node pack's `SolH3DWDHead` / `MiniMaxH3DWDNormOut` on ComfyUI's
//! `NonCausalViT3DDecoder`, comfy_kitchen's ConvRot dequantization and the
//! pack's pi-Flow presets, torch 2.15.0+cpu) on the CPU backend.

use h3_core::backend::Backend;
use h3_core::quant::WeightQuant;
use h3_core::weights::{SafetensorsDir, WeightSource};
use h3_cpu::Cpu;
use h3_dwd::head::DwdHead;
use h3_model::fast_vae::FastVaeConfig;
use std::path::Path;

fn fixture() -> SafetensorsDir {
    SafetensorsDir::open(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dwd_tiny.safetensors"),
    )
    .unwrap()
}

fn meta(src: &SafetensorsDir, k: &str) -> usize {
    src.metadata(k).unwrap().parse().unwrap()
}

/// The fixture's Sol geometry: `FastVaeConfig::h3` with its small sizes.
fn tiny_cfg(src: &SafetensorsDir) -> FastVaeConfig {
    let heads = meta(src, "heads");
    let head_dim = meta(src, "head_dim");
    FastVaeConfig {
        latent: 0,
        heads,
        head_dim,
        layers: meta(src, "layers"),
        registers: meta(src, "registers"),
        window: meta(src, "window"),
        rot: head_dim * 3 / 4,
        ..FastVaeConfig::h3()
    }
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn get(src: &SafetensorsDir, k: &str) -> Vec<f32> {
    let s = src.shape(k).unwrap();
    src.get(k, &s).unwrap()
}

#[test]
fn head_matches_the_reference() {
    let src = fixture();
    let be = Cpu;
    let cfg = tiny_cfg(&src);
    let eps: f32 = src.metadata("eps").unwrap().parse().unwrap();
    let head = DwdHead::load(&be, cfg.clone(), &src, eps, WeightQuant::Native).unwrap();
    let g: Vec<usize> = src
        .metadata("grid")
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let (t, h, w) = (g[0], g[1], g[2]);
    let feats = get(&src, "in.features");
    let t_emb = get(&src, "in.t_emb");
    let rows = be.upload(&feats);

    // The modulated norm.
    let normed = head.norm(&be, &rows, t * h * w, &t_emb).unwrap();
    let want = get(&src, "out.normed");
    let got = be.download(&normed);
    assert!(rel(&got, &want) < 1e-5, "norm {}", rel(&got, &want));

    // The expansion onto Sol rows: the reference keeps them block-major (a
    // block's tokens, then its global rows), h3 tokens first.
    let x = be.download(&head.expand(&be, &normed, (t, h, w)));
    let exp = get(&src, "out.expanded");
    let bounds = get(&src, "out.rows");
    let d = cfg.dim();
    let hw = 4 * h * w;
    let s = cfg.globals();
    let n = t * hw;
    let mut tok = 0;
    for (b, pair) in bounds.chunks_exact(2).enumerate() {
        let (r0, r1) = (pair[0] as usize, pair[1] as usize);
        let nt = r1 - r0 - s;
        let a = &x[tok * d..(tok + nt) * d];
        let e = &exp[r0 * d..(r0 + nt) * d];
        assert!(max_abs(a, e) < 1e-5, "block {b} tokens {}", max_abs(a, e));
        let a = &x[(n + b * s) * d..(n + (b + 1) * s) * d];
        let e = &exp[(r1 - s) * d..r1 * d];
        assert!(max_abs(a, e) < 1e-6, "block {b} globals");
        tok += nt;
    }
    assert_eq!(tok, n);

    // The whole head.
    let px = head.decode(&be, &rows, (t, h, w), &t_emb).unwrap();
    let want = get(&src, "out.image");
    let ws = src.shape("out.image").unwrap(); // [F, 3, H, W]
    assert_eq!((px.c, px.t, px.h, px.w), (ws[1], ws[0], ws[2], ws[3]));
    // h3 volumes are channel-major [3, F, H, W].
    let mut want_cm = vec![0f32; want.len()];
    let (f, c, ph, pw) = (ws[0], ws[1], ws[2], ws[3]);
    for fi in 0..f {
        for ci in 0..c {
            let src_o = (fi * c + ci) * ph * pw;
            let dst_o = (ci * f + fi) * ph * pw;
            want_cm[dst_o..dst_o + ph * pw].copy_from_slice(&want[src_o..src_o + ph * pw]);
        }
    }
    let e = max_abs(&px.data, &want_cm);
    assert!(
        e < 2e-5,
        "pixels max abs {e}, rel {}",
        rel(&px.data, &want_cm)
    );
}

#[test]
fn convrot_matches_comfy_kitchen() {
    let src = fixture();
    let q: Vec<i8> = get(&src, "convrot.q").iter().map(|&v| v as i8).collect();
    let scale = get(&src, "convrot.scale");
    let want = get(&src, "convrot.w");
    let (rows, cols) = (scale.len(), q.len() / scale.len());
    let w = h3_dwd::convrot::dequantize(&q, &scale, rows, cols, Some(256)).unwrap();
    // Summation order only (the reference multiplies by the dense H).
    assert!(max_abs(&w, &want) < 1e-5, "{}", max_abs(&w, &want));
}

#[test]
fn modes_match_the_node_pack() {
    let s = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dwd_sigmas.json"),
    )
    .unwrap();
    let v: serde_json::Value = serde_json::from_str(&s).unwrap();
    let mut seen = 0;
    for (name, m) in v.as_object().unwrap() {
        let mode = h3_dwd::sampler::MODES
            .into_iter()
            .find(|x| {
                x.steps as u64 == m["steps"].as_u64().unwrap()
                    && x.split as u64 == m["split_step"].as_u64().unwrap()
            })
            .unwrap_or_else(|| panic!("no mode for {name}"));
        assert_eq!(mode.max_raw_t, m["max_raw_t"].as_f64().unwrap() as f32);
        assert_eq!(
            mode.final_step_size_scale,
            m["final_step_size_scale"].as_f64().unwrap() as f32
        );
        let want: Vec<f32> = m["sigmas"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let got = mode.sigmas();
        assert!(max_abs(&got, &want) < 1e-6, "{name}: {got:?} vs {want:?}");
        seen += 1;
    }
    assert_eq!(seen, 3);
}

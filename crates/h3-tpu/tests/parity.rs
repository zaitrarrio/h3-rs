//! The StableHLO lowering against the PyTorch reference itself: the tiny DiT
//! fixture of `h3-model` (`scripts/reference/make_fixtures.py`, FastVideo's
//! own forward) run on this backend. `h3 check` compares with the CPU
//! backend; this compares with torch, so the two oracles are independent.
//!
//! Skips without a device (`H3_TPU_PLUGIN` / `H3_TPU_BRIDGE`).

use h3_core::Backend;
use h3_core::{
    config::H3Config,
    packing::{self, Anchor},
    weights::{SafetensorsDir, WeightSource},
};
use h3_model::dit::{Attention, H3Dit, LoadOptions};
use std::path::PathBuf;

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
fn torch_parity_dit() {
    if std::env::var("H3_TPU_BRIDGE").is_err()
        && std::env::var("H3_TPU_PLUGIN").is_err()
        && std::env::var("TPU_LIBRARY_PATH").is_err()
    {
        eprintln!("skipping: set H3_TPU_PLUGIN or H3_TPU_BRIDGE");
        return;
    }
    let be = h3_tpu::Tpu::new().expect("the TPU backend opens");
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../h3-model/tests/fixtures/h3_dit_tiny.safetensors");
    let src = SafetensorsDir::open(&p).expect("the committed DiT fixture opens");
    let cfg = H3Config::tiny();
    let dit = H3Dit::load(&be, cfg.clone(), &src, &LoadOptions::default(), &[]).unwrap();
    let tags: Vec<u8> = src
        .get("input.text_tags", &[6])
        .unwrap()
        .iter()
        .map(|v| *v as u8)
        .collect();
    let layout = packing::build_layout(&tags, 2, 4, 6, 5, cfg.patch, &[Anchor::First]).unwrap();
    let text = dit.refine_text(&be, &src.get("input.text", &[6, cfg.text_dim]).unwrap());
    let ws = dit
        .workspace(
            &be,
            &layout,
            usize::MAX,
            Attention::Dense {
                qk8: false,
                pv8: false,
            },
        )
        .unwrap();
    let tables = dit
        .adaln_tables(&be, &src, &[], &[0.25, 0.7, 0.999, 1.0], None)
        .unwrap();
    let (unique, inverse) = packing::row_timesteps(&layout, 0.25, 0.7, 0.999, 1.0);
    let mods = dit
        .step_mods(&be, &tables, &unique, &inverse, &layout.token_tags, false)
        .unwrap();
    let nv = layout.video_indices.len();
    let na = layout.audio_indices.len();
    let video = be.upload(
        &src.get("input.video_rows", &[nv, cfg.video_patch_dim()])
            .unwrap(),
    );
    let audio = be.upload(
        &src.get("input.audio_rows", &[na, cfg.audio_in_channels])
            .unwrap(),
    );
    let (vo, ao) = (
        be.alloc(nv * cfg.video_patch_dim()),
        be.alloc(na * cfg.audio_in_channels),
    );
    dit.forward(&be, &ws, &video, &audio, &text, &mods, None, &vo, &ao);
    let ev = src
        .get("expected.video", &[nv, cfg.video_patch_dim()])
        .unwrap();
    let ea = src
        .get("expected.audio", &[na, cfg.audio_in_channels])
        .unwrap();
    let (rv, ra) = (rel(&be.download(&vo), &ev), rel(&be.download(&ao), &ea));
    // The fixture's own bound in f32; bf16 activations sit in CUDA's band.
    let tol = if be.name().contains("bf16") {
        3e-2
    } else {
        2e-3
    };
    eprintln!(
        "{}: video {rv:.2e} audio {ra:.2e} (tolerance {tol:.0e})",
        be.name()
    );
    assert!(rv < tol && ra < tol, "video {rv:.2e} audio {ra:.2e}");
}

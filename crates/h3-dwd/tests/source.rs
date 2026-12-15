// SPDX-License-Identifier: AGPL-3.0-or-later
//! The adapter overlay on a ComfyUI single-file base: F16 replacements,
//! INT8 ConvRot replacements (with `fc1`'s halves exchanged into Diffusers
//! order), the base where the adapter has nothing, and unknown keys.

use h3_core::export::{Tensor, f32_bytes, write};
use h3_core::weights::{ComfySource, SafetensorsDir, WeightSource};
use h3_dwd::source::DwdSource;
use safetensors::Dtype;
use std::collections::HashMap;

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect()
}

#[test]
fn overlay_replaces_dequantizes_and_reorders() {
    let dir = std::env::temp_dir().join(format!("h3-dwd-src-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ramp = |n: usize, s: f32| (0..n).map(|i| i as f32 * s).collect::<Vec<f32>>();
    let (inp, ff) = (256, 4);
    let base: Vec<Tensor> = vec![
        (
            "video_patch_proj.weight".into(),
            Dtype::F32,
            vec![2, 2],
            f32_bytes(&ramp(4, 1.0)),
        ),
        (
            "blocks.0.attn.qkv_proj.weight".into(),
            Dtype::F32,
            vec![6, 2],
            f32_bytes(&ramp(12, 1.0)),
        ),
        (
            "blocks.0.mlp.fc1.weight".into(),
            Dtype::F32,
            vec![ff, inp],
            f32_bytes(&ramp(ff * inp, 0.5)),
        ),
        (
            "blocks.0.adaln_proj.linear.weight".into(),
            Dtype::F32,
            vec![6, 2],
            f32_bytes(&ramp(12, 2.0)),
        ),
        (
            "final_layer.video_out.weight".into(),
            Dtype::F32,
            vec![3, 2],
            f32_bytes(&ramp(6, 3.0)),
        ),
    ];
    let bp = dir.join("base.safetensors");
    write(&bp, &base, HashMap::new()).unwrap();
    let adaln = ramp(12, -0.25);
    let codes: Vec<i8> = (0..ff * inp).map(|i| ((i * 37) % 255) as i8).collect();
    let scale = vec![0.01f32, 0.02, 0.03, 0.04];
    let quant = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#.to_vec();
    let adapter: Vec<Tensor> = vec![
        (
            "blocks.0.adaln_proj.linear.weight".into(),
            Dtype::F16,
            vec![6, 2],
            f16_bytes(&adaln),
        ),
        (
            "blocks.0.mlp.fc1.weight".into(),
            Dtype::I8,
            vec![ff, inp],
            codes.iter().map(|&c| c as u8).collect(),
        ),
        (
            "blocks.0.mlp.fc1.weight_scale".into(),
            Dtype::F32,
            vec![ff, 1],
            f32_bytes(&scale),
        ),
        (
            "blocks.0.mlp.fc1.comfy_quant".into(),
            Dtype::U8,
            vec![quant.len()],
            quant,
        ),
        (
            "blocks.0.attn.out_proj.lora_A.weight".into(),
            Dtype::F32,
            vec![1, 2],
            f32_bytes(&[1.0, 2.0]),
        ),
        (
            "blocks.0.attn.out_proj.lora_B.weight".into(),
            Dtype::F32,
            vec![2, 1],
            f32_bytes(&[1.0, 2.0]),
        ),
        (
            "dwd_norm_out.linear.weight".into(),
            Dtype::F32,
            vec![4, 2],
            f32_bytes(&ramp(8, 1.0)),
        ),
        (
            "blocks.0.bogus.weight".into(),
            Dtype::F32,
            vec![1],
            f32_bytes(&[0.0]),
        ),
    ];
    let ap = dir.join("adapter.safetensors");
    write(&ap, &adapter, HashMap::new()).unwrap();

    let raw = SafetensorsDir::open(&bp).unwrap();
    assert!(ComfySource::detect(&raw));
    let base = ComfySource { inner: raw };
    let ad = SafetensorsDir::open(&ap).unwrap();
    let src = DwdSource {
        base: &base,
        adapter: &ad,
    };
    // F16 replacement.
    let got = src
        .get("transformer_blocks.0.adaln_proj.linear.weight", &[6, 2])
        .unwrap();
    assert_eq!(got, adaln);
    // INT8 ConvRot, then fc1's [gate | value] → Diffusers' [value | gate].
    let w = h3_dwd::convrot::dequantize(&codes, &scale, ff, inp, Some(256)).unwrap();
    let want = [&w[2 * inp..], &w[..2 * inp]].concat();
    let got = src
        .get("transformer_blocks.0.ff.net.0.proj.weight", &[ff, inp])
        .unwrap();
    assert_eq!(got, want);
    assert!(
        src.stored("transformer_blocks.0.ff.net.0.proj")
            .unwrap()
            .is_none()
    );
    // The base where the adapter has nothing.
    assert_eq!(src.get("proj_out.weight", &[3, 2]).unwrap(), ramp(6, 3.0));
    assert_eq!(
        src.get("transformer_blocks.0.attn.to_k.weight", &[2, 2])
            .unwrap(),
        ramp(12, 1.0)[4..8].to_vec()
    );
    // A wrong shape is an error, not a silent reshape.
    assert!(
        src.get("transformer_blocks.0.adaln_proj.linear.weight", &[2, 6])
            .is_err()
    );
    assert_eq!(
        src.unknown_keys(),
        vec!["blocks.0.bogus.weight".to_string()]
    );
}

// SPDX-License-Identifier: AGPL-3.0-or-later
//! The two-stage run end to end on the tiny models (synthetic weights, CPU):
//! both stages, the upscaler between them, the head at stage 2's last step.

use h3_core::config::{AudioVaeConfig, H3Config, UpscalerConfig};
use h3_core::quant::WeightQuant;
use h3_core::rng::Rng;
use h3_core::weights::Synthetic;
use h3_cpu::Cpu;
use h3_dwd::head::DwdHead;
use h3_dwd::pipeline::{Job, UltraFrame, clocks};
use h3_dwd::sampler::FAST;
use h3_model::audio_vae::AudioVae;
use h3_model::dit::{Attention, H3Dit, LoadOptions};
use h3_model::fast_vae::FastVaeConfig;
use h3_model::pipeline::{Event, Pipeline, Prompt};
use h3_model::upscaler::Upscaler;

fn tiny_head_cfg() -> FastVaeConfig {
    FastVaeConfig {
        latent: 0,
        heads: 2,
        head_dim: 16,
        layers: 2,
        window: 4,
        rot: 12,
        ..FastVaeConfig::h3()
    }
}

#[test]
fn two_stages_run_and_the_head_decodes_the_last_step() {
    let be = Cpu;
    let src = Synthetic { seed: 11 };
    let cfg = H3Config::tiny();
    let dit = H3Dit::load(
        &be,
        cfg.clone(),
        &src,
        &LoadOptions {
            quant: WeightQuant::Native,
            stream_blocks: false,
        },
        &[],
    )
    .unwrap();
    let t_dim = cfg.adaln_rank.unwrap_or(cfg.time_embed_dim);
    let uf = UltraFrame {
        pipe: Pipeline {
            dit,
            vae: None,
            audio_vae: Some(
                AudioVae::load(&be, AudioVaeConfig::tiny(), &src, false, true).unwrap(),
            ),
            tae: None,
        },
        head: DwdHead::load_with_dims(
            &be,
            tiny_head_cfg(),
            &src,
            cfg.hidden,
            t_dim,
            cfg.final_norm_eps,
            WeightQuant::Native,
        )
        .unwrap(),
        upscaler: Upscaler::load(&be, UpscalerConfig::tiny(), &src).unwrap(),
    };
    let mut r = Rng::new(5);
    let job = Job {
        prompt: Prompt::text_only(r.normal(4 * cfg.text_dim), cfg.text_dim),
        low: (64, 32),
        high: (128, 64),
        frames: 124,
        seed: 3,
        mode: FAST,
        attention: Attention::Dense {
            qk8: false,
            pv8: false,
        },
        ffn_chunk: usize::MAX,
    };
    let mut steps = Vec::new();
    let clip = uf
        .run(&be, &src, &[], None, &job, &mut |e| {
            if let Event::Step { index, total, .. } = e {
                steps.push((index, total));
            }
        })
        .unwrap();
    // Stage 1 runs `split` forwards, stage 2 the rest.
    assert_eq!(steps, vec![(0, 2), (1, 2), (0, 1)]);
    let v = &clip.video;
    assert_eq!((v.c, v.t, v.h, v.w), (3, 124, 64, 128));
    assert!(v.data.iter().all(|p| (0.0..=1.0).contains(p)));
    let spread = v
        .data
        .iter()
        .fold((1f32, 0f32), |(lo, hi), &p| (lo.min(p), hi.max(p)));
    assert!(spread.1 - spread.0 > 0.1, "flat pixels {spread:?}");
    let a = clip.audio.as_ref().unwrap();
    assert!(!a[0].is_empty() && a[0].iter().all(|x| x.is_finite()));
    // The tables both stages ask for.
    let ts = clocks(&FAST);
    assert!(ts.contains(&1.0) && ts.len() == 1 + 2 * FAST.steps);
}

#[test]
fn check_passes_on_the_cpu() {
    for c in h3_dwd::check::run(&Cpu, 1e-6).unwrap() {
        assert!(c.ok(), "{}: {}", c.name, c.err);
    }
}

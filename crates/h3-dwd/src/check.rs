// SPDX-License-Identifier: AGPL-3.0-or-later
//! Backend conformance of the DWD head: the tiny head on synthetic weights
//! on `be` against the CPU reference, in the spirit of `h3 check` (which
//! cannot hold this crate's cases: h3-model is not AGPL). Run by `h3
//! ultraframe-check --backend <b>` and the crate's tests.

use crate::head::DwdHead;
use h3_core::Result;
use h3_core::backend::Backend;
use h3_core::quant::WeightQuant;
use h3_core::rng::Rng;
use h3_core::weights::Synthetic;
use h3_cpu::Cpu;
use h3_model::fast_vae::FastVaeConfig;

/// One case: its name, the largest error relative to the reference's
/// largest magnitude, and the tolerance.
pub struct Case {
    pub name: String,
    pub err: f32,
    pub tol: f32,
}

impl Case {
    pub fn ok(&self) -> bool {
        self.err.is_finite() && self.err <= self.tol
    }
}

fn err(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, |m, v| if v.is_nan() { f32::NAN } else { m.max(v) })
        / scale
}

fn tiny(layers: usize, window: usize) -> FastVaeConfig {
    FastVaeConfig {
        latent: 0,
        heads: 2,
        head_dim: 16,
        layers,
        window,
        rot: 12,
        ..FastVaeConfig::h3()
    }
}

/// The cases on `be`; `tol` is the backend's op tolerance (`h3 check`'s:
/// 3e-2 for bf16 activations, 1e-2 WebGPU, 2e-3 f32).
pub fn run<B: Backend>(be: &B, tol: f32) -> Result<Vec<Case>> {
    let mut out = Vec::new();
    let (hidden, t_dim) = (24, 8);
    // Grids: one native block; two (5 + 2 latents) with shifted windows that
    // split the Sol grid; a wide one with several windows per axis.
    for (layers, window, (t, h, w)) in [(1, 4, (3, 1, 2)), (2, 4, (7, 2, 3)), (2, 4, (6, 3, 5))] {
        let cfg = tiny(layers, window);
        let src = Synthetic { seed: 17 };
        let mut rng = Rng::new(9);
        let feats = rng.normal(t * h * w * hidden);
        let t_emb = rng.normal(t_dim);
        let reference = {
            let head = DwdHead::load_with_dims(
                &Cpu,
                cfg.clone(),
                &src,
                hidden,
                t_dim,
                1e-5,
                WeightQuant::Native,
            )?;
            head.decode(&Cpu, &Cpu.upload(&feats), (t, h, w), &t_emb)?
        };
        let head = DwdHead::load_with_dims(
            be,
            cfg.clone(),
            &src,
            hidden,
            t_dim,
            1e-5,
            WeightQuant::Native,
        )?;
        let got = head.decode(be, &be.upload(&feats), (t, h, w), &t_emb)?;
        out.push(Case {
            name: format!("dwd head {layers} layers, window {window}, grid {t}x{h}x{w}"),
            err: err(&got.data, &reference.data),
            tol,
        });
    }
    Ok(out)
}

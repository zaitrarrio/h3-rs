// SPDX-License-Identifier: AGPL-3.0-or-later
//! The pi-Flow schedules of DWD UltraFrame's modes (`nodes.MODE_PRESETS`,
//! `_compute_piflow_sigmas`, ComfyUI-piFlow's `get_piflow_schedule`).
//!
//! `raw_t = linspace(max, (max − min)·fss / (steps − 1 + fss) + min,
//! steps)`, `σ = 12·t / (1 + 11·t)` (MiniMax H3's video shift), then 0. The
//! first `split` sigmas run at the low-resolution canvas (their run ends at
//! 0: ComfyUI's `denoised_output`), the latent is upscaled, re-noised to
//! `sigmas[split]` and the rest run at the high resolution.
//!
//! Audio rides along on the audio shift (6): ComfyUI carries it as `y =
//! (σ_v / σ_a)·x_a` through one sampler, which is plain Euler on the audio
//! sigmas `σ_a = shift(unshift(σ_v, 12), 6)` ([`audio_sigma`]).

use h3_core::schedule::{Schedule, StepRule, linspace_f32, shift_sigma};
use h3_core::{Error, Result};

pub const SHIFT_VIDEO: f32 = 12.0;
pub const SHIFT_AUDIO: f32 = 6.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mode {
    pub name: &'static str,
    pub steps: usize,
    pub split: usize,
    pub min_raw_t: f32,
    pub max_raw_t: f32,
    pub final_step_size_scale: f32,
}

/// "2+1 Fast (3 steps — Recommended)".
pub const FAST: Mode = Mode {
    name: "fast",
    steps: 3,
    split: 2,
    min_raw_t: 0.0,
    max_raw_t: 0.96,
    final_step_size_scale: 0.45,
};
/// "3+1 Cinema (4 steps — Max Quality)".
pub const CINEMA: Mode = Mode {
    name: "cinema",
    steps: 4,
    split: 3,
    min_raw_t: 0.0,
    max_raw_t: 0.96,
    final_step_size_scale: 0.70,
};
/// "1+1 Draft (2 steps — Ultra-Fast)".
pub const DRAFT: Mode = Mode {
    name: "draft",
    steps: 2,
    split: 1,
    min_raw_t: 0.0,
    max_raw_t: 0.93,
    final_step_size_scale: 0.85,
};
pub const MODES: [Mode; 3] = [FAST, CINEMA, DRAFT];

impl Mode {
    pub fn by_name(name: &str) -> Result<Mode> {
        MODES
            .into_iter()
            .find(|m| m.name == name)
            .ok_or_else(|| Error::Config(format!("DWD mode `{name}`: one of fast, cinema, draft")))
    }

    /// `steps + 1` video sigmas ending at 0.
    pub fn sigmas(&self) -> Vec<f32> {
        piflow_sigmas(
            self.steps,
            self.min_raw_t,
            self.max_raw_t,
            self.final_step_size_scale,
            SHIFT_VIDEO,
        )
    }

    /// `(stage 1, stage 2)` video sigmas: `[σ0 … σ_{split−1}, 0]` and
    /// `[σ_split … 0]`.
    pub fn stages(&self) -> (Vec<f32>, Vec<f32>) {
        let s = self.sigmas();
        let mut first = s[..self.split].to_vec();
        first.push(0.0);
        (first, s[self.split..].to_vec())
    }
}

/// ComfyUI-piFlow's schedule in f32 (`torch.linspace` on the raw clock).
pub fn piflow_sigmas(steps: usize, min: f32, max: f32, fss: f32, shift: f32) -> Vec<f32> {
    let end = (max - min) * fss / (steps as f32 - 1.0 + fss) + min;
    let mut s: Vec<f32> = linspace_f32(max, end, steps)
        .into_iter()
        .map(|t| shift * t / (1.0 + (shift - 1.0) * t))
        .collect();
    s.push(0.0);
    s
}

/// The audio sigma riding with video sigma `sv`: unshift by the video
/// shift, shift by the audio one (`time_shift_sigma`).
pub fn audio_sigma(sv: f32, video: f32, audio: f32) -> f32 {
    let base = sv / (video + sv * (1.0 - video));
    shift_sigma(base, audio)
}

/// Video and audio schedules for a list of video sigmas ending at 0.
pub fn schedules(video: &[f32]) -> Result<(Schedule, Schedule)> {
    let audio: Vec<f32> = video
        .iter()
        .map(|&s| audio_sigma(s, SHIFT_VIDEO, SHIFT_AUDIO))
        .collect();
    Ok((
        Schedule::from_sigmas(video.to_vec(), StepRule::Euler)?,
        Schedule::from_sigmas(audio, StepRule::Euler)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_sigma_inverts_the_video_shift() {
        for b in [0.0f32, 0.1, 0.5, 0.9, 1.0] {
            let sv = shift_sigma(b, SHIFT_VIDEO);
            let sa = audio_sigma(sv, SHIFT_VIDEO, SHIFT_AUDIO);
            assert!((sa - shift_sigma(b, SHIFT_AUDIO)).abs() < 1e-6, "{b}");
        }
    }

    #[test]
    fn stages_split_the_ladder() {
        let (a, b) = FAST.stages();
        let s = FAST.sigmas();
        assert_eq!(a, vec![s[0], s[1], 0.0]);
        assert_eq!(b, vec![s[2], 0.0]);
        for m in MODES {
            let (a, b) = m.stages();
            assert_eq!(a.len() - 1 + b.len() - 1, m.steps);
            schedules(&a).unwrap();
            schedules(&b).unwrap();
        }
    }
}

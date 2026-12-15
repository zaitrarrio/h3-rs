// SPDX-License-Identifier: AGPL-3.0-or-later
//! DWD UltraFrame's two-stage text-to-video-and-audio run (the node pack's
//! `example_workflows/01_…json`): pi-Flow at a low canvas, the latent
//! upscaler, pi-Flow's last step(s) at the high canvas, and the DWD head in
//! place of the VAE decoder.
//!
//! * Stage 1: target video rows start at `σ0·ε` and audio at `σa0·ε`
//!   (ComfyUI's noise scaling of an empty latent), Euler over `[σ0 …
//!   σ_{split−1}, 0]` (the sampler's denoised output).
//! * The video latent is upscaled to the high canvas (the audio passes
//!   through) and re-noised with a fresh draw (seed + 1): `(1 − σ)·z + σ·ε`
//!   at `σ_split` for video, its audio sigma for audio.
//! * Stage 2: Euler over `sigmas[split..]`; at its last step the DiT's
//!   final hidden states of the target video go through [`DwdHead`]. The
//!   audio latents are decoded by the audio VAE.
//!
//! No video VAE is loaded: the pixels come from the head.

use crate::head::{DwdHead, EXPANSION};
use crate::sampler::{Mode, SHIFT_AUDIO, SHIFT_VIDEO, audio_sigma, schedules};
use h3_core::backend::Backend;
use h3_core::lora::Adapter;
use h3_core::packing::Geometry;
use h3_core::weights::WeightSource;
use h3_core::{Error, Result};
use h3_model::dit::{AdalnTables, Attention, Workspace};
use h3_model::pipeline::{
    Event, MemoryRequest, Pipeline, Prompt, Request, SamplerPlan, Timings, patch_rows_of,
};
use h3_model::upscaler::Upscaler;
use h3_model::vae::Volume;
use std::time::Instant;

/// One UltraFrame clip.
#[derive(Clone)]
pub struct Job {
    pub prompt: Prompt,
    /// Stage-1 canvas `(width, height)`.
    pub low: (usize, usize),
    /// Output canvas `(width, height)`.
    pub high: (usize, usize),
    /// `17k + 5` frames.
    pub frames: usize,
    pub seed: u64,
    pub mode: Mode,
    pub attention: Attention,
    pub ffn_chunk: usize,
}

/// Frames in `[0, 1]` (`[3, F, H, W]`), stereo audio, timings per stage.
pub struct Clip {
    pub video: Volume,
    pub audio: Option<[Vec<f32>; 2]>,
    pub sample_rate: usize,
    pub stage1: Timings,
    pub stage2: Timings,
    pub upscale_s: f64,
    pub head_s: f64,
}

pub struct UltraFrame<B: Backend> {
    /// The patched DiT (and the audio VAE); no video VAE.
    pub pipe: Pipeline<B>,
    pub head: DwdHead<B>,
    pub upscaler: Upscaler<B>,
}

fn request(job: &Job, (w, h): (usize, usize), seed: u64, video: &[f32]) -> Result<Request> {
    let (vs, as_) = schedules(video)?;
    Ok(Request {
        prompt: job.prompt.clone(),
        geometry: Geometry {
            width: w,
            height: h,
            frames: job.frames,
        },
        seed,
        keyframes: vec![],
        references: vec![],
        continuation: None,
        memory: MemoryRequest::default(),
        sampler: SamplerPlan::Schedules {
            video: vs,
            audio: as_,
        },
        attention: job.attention,
        dense_first_steps: 0,
        ffn_chunk: job.ffn_chunk,
        tiling: None,
        preview: false,
    })
}

/// `rows[off..off + n·w] = a·rows + b·other` (host).
fn blend(rows: &mut [f32], a: f32, other: Option<&[f32]>, b: f32) {
    match other {
        Some(o) => rows
            .iter_mut()
            .zip(o)
            .for_each(|(x, &y)| *x = a * y + b * *x),
        None => rows.iter_mut().for_each(|x| *x *= b),
    }
}

impl<B: Backend> UltraFrame<B> {
    /// The target video's rows of a workspace's hidden states, contiguous
    /// `[n, hidden]` in video-row order (`nc` condition rows skipped).
    fn target_hidden(&self, be: &B, ws: &Workspace<B>, nc: usize, n: usize) -> B::Buf {
        let d = self.pipe.dit.cfg.hidden;
        let out = be.alloc(n * d);
        for r in &ws.video_runs {
            let (lo, hi) = (r.offset.max(nc), (r.offset + r.rows).min(nc + n));
            if lo < hi {
                be.copy(
                    ws.hidden(),
                    (r.start + lo - r.offset) * d,
                    &out,
                    (lo - nc) * d,
                    (hi - lo) * d,
                );
            }
        }
        out
    }

    /// Run `job`. `tables` must cover both stages' clocks (else they are
    /// computed per stage from `src`).
    pub fn run(
        &self,
        be: &B,
        src: &dyn WeightSource,
        adapters: &[Adapter],
        tables: Option<&AdalnTables>,
        job: &Job,
        on: &mut dyn FnMut(Event<'_>),
    ) -> Result<Clip> {
        let cfg = &self.pipe.dit.cfg;
        let (vp, ap) = (cfg.video_patch_dim(), cfg.audio_in_channels);
        let (first, second) = job.mode.stages();
        if second.len() < 2 {
            return Err(Error::Config("the second stage needs a step".into()));
        }

        // Stage 1 at the low canvas.
        let mut t1 = Timings::default();
        let req1 = request(job, job.low, job.seed, &first)?;
        let mut prep = self.pipe.prepare(be, &req1)?;
        let (nvc, nac) = (
            prep.layout.num_condition_video_rows * vp,
            prep.layout.num_condition_audio_rows * ap,
        );
        blend(&mut prep.video_rows[nvc..], 0.0, None, first[0]);
        let sa0 = audio_sigma(first[0], SHIFT_VIDEO, SHIFT_AUDIO);
        blend(&mut prep.audio_rows[nac..], 0.0, None, sa0);
        let (latent, audio) = self
            .pipe
            .denoise(be, src, adapters, tables, &req1, &prep, &mut t1, on)?;

        // Upscale and re-noise.
        let t0 = Instant::now();
        let (hw, hh) = job.high;
        let up = self.upscaler.upscale(be, &latent, (hh, hw))?;
        drop(latent);
        let upscale_s = t0.elapsed().as_secs_f64();
        let req2 = request(job, job.high, job.seed.wrapping_add(1), &second)?;
        let mut prep2 = self.pipe.prepare(be, &req2)?;
        let (lt, lh, lw) = req2.geometry.latent(16);
        if (up.t, up.h, up.w) != (lt, lh, lw) {
            return Err(Error::Geometry(format!(
                "the upscaled latent is {}×{}×{}, the high canvas needs {lt}×{lh}×{lw}",
                up.t, up.h, up.w
            )));
        }
        let nvc2 = prep2.layout.num_condition_video_rows * vp;
        let nac2 = prep2.layout.num_condition_audio_rows * ap;
        let s = second[0];
        blend(
            &mut prep2.video_rows[nvc2..],
            1.0 - s,
            Some(&patch_rows_of(&up, cfg.patch)),
            s,
        );
        drop(up);
        let sa = audio_sigma(s, SHIFT_VIDEO, SHIFT_AUDIO);
        if prep2.audio_rows.len() - nac2 != audio.len() {
            return Err(Error::Geometry("the stages' audio lengths differ".into()));
        }
        blend(&mut prep2.audio_rows[nac2..], 1.0 - sa, Some(&audio), sa);

        // Stage 2 at the high canvas; the head at its last step.
        let mut t2 = Timings::default();
        let n_tok = prep2.layout.num_target_video_rows();
        let nc_tok = prep2.layout.num_condition_video_rows;
        let grid = (lt, lh / EXPANSION, lw / EXPANSION);
        if grid.0 * grid.1 * grid.2 != n_tok {
            return Err(Error::Geometry(format!(
                "{n_tok} target video tokens for a {grid:?} grid"
            )));
        }
        let mut pixels: Option<Volume> = None;
        let mut head_s = 0.0;
        let tv_last = 1.0 - second[second.len() - 2];
        let mut hook = |ws: &Workspace<B>, i: usize, steps: usize| -> Result<()> {
            if i + 1 == steps {
                let t0 = Instant::now();
                let rows = self.target_hidden(be, ws, nc_tok, n_tok);
                let t_emb = self.pipe.dit.time.adaln_input(tv_last);
                let v = self.head.decode(be, &rows, grid, &t_emb)?;
                head_s = t0.elapsed().as_secs_f64();
                // H3_DWD_DUMP=DIR: the head's inputs, stages and output as raw
                // f32 (`rows`, `normed`, `expanded`, `refined`, `pixels`,
                // `meta.txt`), for another implementation of the head to be
                // compared on real weights (fastvideo-rs's `ultraframe check
                // --dump`). Off the clip's path: the bytes are unchanged.
                if let Ok(dir) = std::env::var("H3_DWD_DUMP") {
                    dump_head(&dir, &be.download(&rows), grid, &t_emb, &v)?;
                    let names = ["normed.f32", "expanded.f32", "refined.f32"];
                    for (name, x) in names
                        .iter()
                        .zip(self.head.decode_stages(be, &rows, grid, &t_emb)?)
                    {
                        let b: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
                        std::fs::write(std::path::Path::new(&dir).join(name), b)
                            .map_err(|e| Error::Weights(format!("H3_DWD_DUMP {dir}: {e}")))?;
                    }
                }
                pixels = Some(v);
            }
            Ok(())
        };
        let (_, audio2) = self.pipe.denoise_with(
            be,
            src,
            adapters,
            tables,
            &req2,
            &prep2,
            &mut t2,
            on,
            Some(&mut hook),
        )?;
        let video = pixels.ok_or_else(|| Error::Msg("the DWD head did not run".into()))?;
        let (audio, sample_rate) = match &self.pipe.audio_vae {
            Some(avae) => (
                Some(self.pipe.decode_audio(
                    be,
                    &audio2,
                    prep2.layout.num_audio_latents,
                    &mut t2,
                )?),
                avae.cfg.sample_rate,
            ),
            None => (None, 0),
        };
        Ok(Clip {
            video,
            audio,
            sample_rate,
            stage1: t1,
            stage2: t2,
            upscale_s,
            head_s,
        })
    }
}

/// The clean times both stages of `mode` ask of the AdaLN tables (video
/// and audio clocks, plus 1 for condition rows).
pub fn clocks(mode: &Mode) -> Vec<f32> {
    let mut ts = vec![1.0f32];
    let (a, b) = mode.stages();
    for s in a.iter().chain(&b) {
        if *s > 0.0 {
            ts.push(1.0 - s);
            ts.push(1.0 - audio_sigma(*s, SHIFT_VIDEO, SHIFT_AUDIO));
        }
    }
    ts.sort_by(|x, y| x.total_cmp(y));
    ts.dedup();
    ts
}

/// `H3_DWD_DUMP`'s files: `rows.f32` `[t·h·w, hidden]`, `pixels.f32`
/// `[c, f, H, W]` in `[0, 1]`, `meta.txt` (`grid t h w`, `pixels c f H W`,
/// `t_emb …`).
fn dump_head(
    dir: &str,
    rows: &[f32],
    (t, h, w): (usize, usize, usize),
    t_emb: &[f32],
    v: &Volume,
) -> Result<()> {
    let io = |e: std::io::Error| Error::Weights(format!("H3_DWD_DUMP {dir}: {e}"));
    let dir = std::path::Path::new(dir);
    std::fs::create_dir_all(dir).map_err(io)?;
    let bytes = |x: &[f32]| x.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    std::fs::write(dir.join("rows.f32"), bytes(rows)).map_err(io)?;
    std::fs::write(dir.join("pixels.f32"), bytes(&v.data)).map_err(io)?;
    let te: Vec<String> = t_emb.iter().map(|x| format!("{x:e}")).collect();
    std::fs::write(
        dir.join("meta.txt"),
        format!(
            "grid {t} {h} {w}\npixels {} {} {} {}\nt_emb {}\n",
            v.c,
            v.t,
            v.h,
            v.w,
            te.join(" ")
        ),
    )
    .map_err(io)
}

//! LongLive-H3's chunked autoregressive sampler (`Andyson/LongLive-H3`,
//! `h3_inference/sampler.py`) on the H3 DiT, in K/V-cached form.
//!
//! The release recomputes every earlier chunk at every evaluation; its
//! attention groups are whole chunks (text → text; chunk `c` → text, chunk 0,
//! chunks `c − 2`, `c − 1`, itself), a finished chunk's input, clock and
//! positions never change, so its keys and values never change either. Here
//! the text runs once, each finished chunk runs once more as context (clock
//! 0.999, input `0.999 · clean + 0.001 · context noise`) and leaves its keys
//! and values in a slot, and each evaluation runs the current chunk's rows
//! alone against the slots it reads ([`H3Dit::forward_pass`]). Slots: text,
//! memory pictures, chunk 0, and a two-slot ring for the rest (chunk `c ≥ 1`
//! in `3 + c mod 2`: chunk `c − 1`'s context pass overwrites chunk `c − 3`,
//! which that pass still reads, layer by layer after the gather).
//!
//! Memory pictures (Agentic LongLive's G / M images, [`MemoryInput`]) are the
//! worker's `core.generate`: right after the text pass their normalised
//! latents, noised to the context clock with the memory generator's own
//! draw (`0.999 · lat + 0.001 · ε`, [`Noise::memory_draw`]), are patchified,
//! filtered by the keep mask (dropped rows and their positions never enter
//! the cache), projected by `proj_in` and run as one video-only pass that
//! reads the text and writes the memory slot; every later pass reads
//! `[text | memory | chunk 0 | ring | own rows]`.
//!
//! The latent state stays on the host in f32 as in the release (`clean = x +
//! σ·v`, `x' = (1 − σ')·clean + σ'·noise`, x0-prediction with fresh noise),
//! and noise is drawn in the release's order and native shapes: the video
//! noise `[24, T, H, W]`, the audio noise `[2, 32, A]`, their context twins,
//! then after every evaluation one video and one audio tensor of the
//! chunk's size ([`Noise`]; [`Replay`] plays back torch's draws).

use crate::{
    dit::{Attention, H3Dit, KvCache, PassInput, StepMods, Workspace},
    pipeline::patch_rows_of,
    vae::Volume,
};
use h3_core::{
    Error, Result,
    backend::{Backend, Rope},
    chunked::{CONTEXT_CLOCK, ChunkGeometry, MEMORY_NOISE_SEED, chunk_sigmas},
    packing::{AUDIO_CHANNELS, AUDIO_TAG, TEXT_TAG, VIDEO_TAG},
    rng::Rng,
    rope::h3_rope,
    schedule::Shifts,
};
use std::collections::VecDeque;
use std::time::Instant;

/// Evaluations per chunk and their sigmas.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkPlan {
    pub nfe: usize,
    pub video_sigmas: Vec<f32>,
    pub audio_sigmas: Vec<f32>,
}

impl ChunkPlan {
    pub fn new(nfe: usize, shifts: Shifts) -> Result<Self> {
        Ok(Self {
            nfe,
            video_sigmas: chunk_sigmas(nfe, shifts.video as f64)?,
            audio_sigmas: chunk_sigmas(nfe, shifts.audio as f64)?,
        })
    }

    /// Every clean time a run visits (the AdaLN tables it needs), sorted.
    pub fn clocks(&self) -> Vec<f32> {
        let mut t = vec![CONTEXT_CLOCK];
        for s in 0..self.nfe {
            t.push(1.0 - self.video_sigmas[s]);
            t.push(1.0 - self.audio_sigmas[s]);
        }
        t.sort_by(|a, b| a.total_cmp(b));
        t.dedup();
        t
    }
}

/// Where the sampler's noise comes from.
pub trait Noise {
    /// `shape.iter().product()` standard-normal values of the run's generator.
    fn draw(&mut self, shape: &[usize]) -> Result<Vec<f32>>;
    /// The memory pictures' context noise `[c_in, pictures, lh, lw]`: the
    /// release draws it from its own generator (seed [`MEMORY_NOISE_SEED`]),
    /// once, after the text pass and before the clip's four draws, so the
    /// run's generator is untouched by it.
    fn memory_draw(&mut self, shape: &[usize]) -> Result<Vec<f32>>;
}

impl Noise for Rng {
    fn draw(&mut self, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(self.normal(shape.iter().product()))
    }
    fn memory_draw(&mut self, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(Rng::new(MEMORY_NOISE_SEED).normal(shape.iter().product()))
    }
}

/// Recorded draws played back in order (a reference run's `torch.randn`).
pub struct Replay(pub VecDeque<Vec<f32>>);

impl Noise for Replay {
    fn draw(&mut self, shape: &[usize]) -> Result<Vec<f32>> {
        let n: usize = shape.iter().product();
        let v = self
            .0
            .pop_front()
            .ok_or_else(|| Error::Msg("the noise replay ran out of draws".into()))?;
        if v.len() != n {
            return Err(Error::Msg(format!(
                "noise replay: next draw has {} values, the sampler asks for {shape:?}",
                v.len()
            )));
        }
        Ok(v)
    }
    /// A recording holds torch's draws in order: the memory generator's draw
    /// comes where it happened, after the text pass.
    fn memory_draw(&mut self, shape: &[usize]) -> Result<Vec<f32>> {
        self.draw(shape)
    }
}

/// Memory pictures of a run: `latents` `[c_in, count, lh, lw]` normalised
/// picture latents at the canvas (each picture one latent frame), picture
/// `j` at `text + offsets[j]` rotary ticks, and `keep` one bool per memory
/// row (`count · rows_per_frame`, picture-major) or every row.
pub struct MemoryInput<'a> {
    pub latents: &'a Volume,
    pub offsets: &'a [f64],
    pub keep: Option<&'a [bool]>,
}

/// One evaluation of the current chunk.
pub struct Evaluation<'a> {
    /// 0-based over the run (`chunk · nfe + stage`).
    pub index: usize,
    pub total: usize,
    pub chunk: usize,
    pub stage: usize,
    /// Wall time of the evaluation, the chunk's context pass included.
    pub secs: f64,
    /// The current chunk's velocity: video `[rows, video_patch_dim]`, audio
    /// `[2, n, audio_in]` (channel-major).
    pub video: &'a [f32],
    pub audio: &'a [f32],
}

/// What a run needs besides the DiT.
pub struct ChunkRun<'a> {
    pub geometry: &'a ChunkGeometry,
    /// Latent canvas `(h, w)` (before patching).
    pub latent_hw: (usize, usize),
    pub plan: &'a ChunkPlan,
    pub attention: Attention,
    pub ffn_chunk: usize,
    /// Start of the generated media after the text, in rotary ticks (0 for
    /// the release's T2VA; the sink layout's `40 · video_start_seconds`).
    pub shift: f64,
    pub memory: Option<MemoryInput<'a>>,
}

/// The sampled clip: video rows `[T·S, video_patch_dim]` (frame-major) and
/// audio rows `[2·A, audio_in]` (channel-major), both normalised latents.
pub struct ChunkOutput {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}

/// Bytes of the K/V cache a run keeps on a device storing `value_bytes`
/// per activation (2 on CUDA, 4 on WebGPU / the CPU), with `memory` rows
/// of memory pictures (`pictures · rows_per_frame` without a keep mask).
pub fn cache_bytes(
    cfg: &h3_core::H3Config,
    g: &ChunkGeometry,
    text: usize,
    memory: usize,
    value_bytes: usize,
) -> usize {
    crate::dit::kv_cache_bytes(cfg, slot_caps(g, text, memory).iter().sum(), value_bytes)
}

const TEXT_SLOT: usize = 0;
const MEMORY_SLOT: usize = 1;

fn slot_of(chunk: usize) -> usize {
    if chunk == 0 { 2 } else { 3 + chunk % 2 }
}

/// Rows of the text slot, the memory slot, chunk 0's and the two ring slots
/// (only chunks that later serve as context are cached: never the last).
fn slot_caps(g: &ChunkGeometry, text: usize, memory: usize) -> [usize; 5] {
    let mut caps = [text, memory, 0, 0, 0];
    for c in 0..g.chunks() - 1 {
        let s = slot_of(c);
        caps[s] = caps[s].max(g.rows(c));
    }
    caps
}

/// Channel-major audio rows `[2, total, a]` → the rows of `range` of both channels.
fn audio_slice(rows: &[f32], total: usize, a: usize, range: std::ops::Range<usize>) -> Vec<f32> {
    let mut out = Vec::with_capacity(AUDIO_CHANNELS * range.len() * a);
    for ch in 0..AUDIO_CHANNELS {
        out.extend_from_slice(&rows[(ch * total + range.start) * a..(ch * total + range.end) * a]);
    }
    out
}

/// Native `[2, a, n]` audio noise → channel-major rows `[2, n, a]`.
fn audio_rows_of(native: &[f32], a: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0; native.len()];
    for ch in 0..AUDIO_CHANNELS {
        for c in 0..a {
            for i in 0..n {
                out[(ch * n + i) * a + c] = native[(ch * a + c) * n + i];
            }
        }
    }
    out
}

impl<B: Backend> H3Dit<B> {
    /// Device AdaLN state of a pass whose rows carry `clocks[i]` and `tags[i]`.
    fn pass_mods(
        &self,
        be: &B,
        tables: &crate::dit::AdalnTables,
        clocks: &[f32],
        tags: &[u8],
    ) -> Result<StepMods<B>> {
        let mut unique = clocks.to_vec();
        unique.sort_by(|a, b| a.total_cmp(b));
        unique.dedup();
        let idx: Vec<u32> = clocks
            .iter()
            .map(|t| unique.iter().position(|u| u == t).unwrap() as u32)
            .collect();
        self.step_mods(be, tables, &unique, &idx, tags, false)
    }

    /// Run LongLive-H3's sampler for a prompt whose refined rows are `text`
    /// (`text_rows` rows, from [`H3Dit::refine_text`]).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_chunked(
        &self,
        be: &B,
        tables: &crate::dit::AdalnTables,
        text: &B::Buf,
        text_rows: usize,
        run: &ChunkRun<'_>,
        noise: &mut dyn Noise,
        on: &mut dyn FnMut(&Evaluation<'_>),
    ) -> Result<ChunkOutput> {
        let cfg = &self.cfg;
        let (g, plan) = (run.geometry, run.plan);
        if !tables.covers(&plan.clocks()) {
            return Err(Error::Config(format!(
                "the AdaLN tables lack some of the chunked sampler's clocks ({:?}); recompute them",
                plan.clocks()
            )));
        }
        let (lh, lw) = run.latent_hw;
        let (lt, na_total) = (g.latent_frames(), g.audio_latents());
        let (vp, ap, c_in) = (
            cfg.video_patch_dim(),
            cfg.audio_in_channels,
            cfg.in_channels,
        );
        let s = g.rows_per_frame;
        let chunks = g.chunks();
        let video_noise_of = |native: Vec<f32>, frames: usize| -> Vec<f32> {
            patch_rows_of(&Volume::from_data(c_in, frames, lh, lw, native), cfg.patch)
        };
        // Memory pictures: one latent frame each at the canvas, and the rows
        // their keep mask leaves.
        let n_mem = run.memory.as_ref().map_or(0, |m| m.latents.t);
        let mem_offsets: &[f64] = run.memory.as_ref().map_or(&[], |m| m.offsets);
        if let Some(m) = &run.memory {
            let z = m.latents;
            if (z.c, z.h, z.w) != (c_in, lh, lw) || z.t == 0 {
                return Err(Error::Geometry(format!(
                    "memory pictures are [{}, {}, {}, {}] latents; the run needs [{c_in}, n ≥ 1, {lh}, {lw}]",
                    z.c, z.t, z.h, z.w
                )));
            }
            if m.offsets.len() != n_mem {
                return Err(Error::Config(format!(
                    "{} memory pictures, {} offsets",
                    n_mem,
                    m.offsets.len()
                )));
            }
            if let Some(k) = m.keep
                && k.len() != n_mem * s
            {
                return Err(Error::Geometry(format!(
                    "the memory keep mask has {} entries, the pictures {} rows",
                    k.len(),
                    n_mem * s
                )));
            }
        }
        let mem_keep: Option<&[bool]> = run.memory.as_ref().and_then(|m| m.keep);
        let mem_rows = mem_keep.map_or(n_mem * s, |k| k.iter().filter(|b| **b).count());
        if n_mem > 0 && mem_rows == 0 {
            return Err(Error::Config(
                "the memory keep mask drops every picture row".into(),
            ));
        }

        // Rotary tables of the text, the memory rows and every chunk's rows.
        let (text_pos, mem_pos, chunk_pos) =
            g.positions_with(text_rows, lh, lw, cfg.patch, run.shift, mem_offsets)?;
        let upload_rope = |pos: &[[f64; 3]]| {
            let r = h3_rope(pos, cfg.rope_freq_dim, cfg.rope_theta);
            (be.upload_table(&r.cos), be.upload_table(&r.sin))
        };
        let text_rope = upload_rope(&text_pos);
        let chunk_rope: Vec<_> = chunk_pos.iter().map(|p| upload_rope(p)).collect();
        let rot = cfg.rotary_dim();
        fn rope<T>(t: &(T, T), rot: usize) -> Rope<'_, T> {
            Rope {
                cos: &t.0,
                sin: &t.1,
                rot,
            }
        }

        let caps = slot_caps(g, text_rows, mem_rows);
        let mut cache = KvCache::new(be, cfg, &caps);
        let ws: Workspace<B> = self.workspace_rows(
            be,
            text_rows.max(g.max_rows()).max(mem_rows),
            g.max_keys(text_rows + mem_rows),
            run.ffn_chunk,
            run.attention,
        )?;
        let video_out = be.alloc(g.max_rows() * vp);
        let audio_out = be.alloc(g.max_rows() * ap);
        let tags_of = |c: usize| -> Vec<u8> {
            let na = AUDIO_CHANNELS * g.audio(c).len();
            (0..g.rows(c))
                .map(|i| if i < na { AUDIO_TAG } else { VIDEO_TAG })
                .collect()
        };

        // The prompt, once: text attends to text only.
        {
            let mods = self.pass_mods(
                be,
                tables,
                &vec![CONTEXT_CLOCK; text_rows],
                &vec![TEXT_TAG; text_rows],
            )?;
            self.forward_pass(
                be,
                &ws,
                PassInput::Text {
                    refined: text,
                    rows: text_rows,
                },
                rope(&text_rope, rot),
                &mods,
                &mut cache,
                &[],
                Some(TEXT_SLOT),
                None,
            );
        }
        // The pictures, once: a video-only pass at the context clock that
        // reads the text and fills the memory slot.
        if let Some(m) = &run.memory {
            let cl = CONTEXT_CLOCK;
            let one_minus = 1.0 - cl;
            let eps = noise.memory_draw(&[c_in, n_mem, lh, lw])?;
            let mixed: Vec<f32> = m
                .latents
                .data
                .iter()
                .zip(&eps)
                .map(|(x, e)| cl * x + one_minus * e)
                .collect();
            let all = patch_rows_of(&Volume::from_data(c_in, n_mem, lh, lw, mixed), cfg.patch);
            let (rows, pos): (Vec<f32>, Vec<[f64; 3]>) = match mem_keep {
                None => (all, mem_pos),
                Some(k) => {
                    let mut rows = Vec::with_capacity(mem_rows * vp);
                    let mut pos = Vec::with_capacity(mem_rows);
                    for (i, &keep) in k.iter().enumerate() {
                        if keep {
                            rows.extend_from_slice(&all[i * vp..(i + 1) * vp]);
                            pos.push(mem_pos[i]);
                        }
                    }
                    (rows, pos)
                }
            };
            let mem_rope = upload_rope(&pos);
            let mods =
                self.pass_mods(be, tables, &vec![cl; mem_rows], &vec![VIDEO_TAG; mem_rows])?;
            let (gv, ga) = (be.upload(&rows), be.alloc(1));
            self.forward_pass(
                be,
                &ws,
                PassInput::Media {
                    audio: &ga,
                    audio_rows: 0,
                    video: &gv,
                    video_rows: mem_rows,
                },
                rope(&mem_rope, rot),
                &mods,
                &mut cache,
                &[TEXT_SLOT],
                Some(MEMORY_SLOT),
                None,
            );
        }
        // The release's four whole-clip draws.
        let video_noise = video_noise_of(noise.draw(&[c_in, lt, lh, lw])?, lt);
        let audio_noise =
            audio_rows_of(&noise.draw(&[AUDIO_CHANNELS, ap, na_total])?, ap, na_total);
        let video_ctx_noise = video_noise_of(noise.draw(&[c_in, lt, lh, lw])?, lt);
        let audio_ctx_noise =
            audio_rows_of(&noise.draw(&[AUDIO_CHANNELS, ap, na_total])?, ap, na_total);

        let reads = |c: usize| -> Vec<usize> {
            std::iter::once(TEXT_SLOT)
                .chain((mem_rows > 0).then_some(MEMORY_SLOT))
                .chain(ChunkGeometry::retained(c).into_iter().map(slot_of))
                .collect()
        };

        let mut video_final: Vec<f32> = Vec::with_capacity(video_noise.len());
        let mut audio_final: Vec<Vec<f32>> = Vec::with_capacity(chunks);
        let total = chunks * plan.nfe;
        for b in 0..chunks {
            let mut t0 = Instant::now();
            if b > 0 {
                // Chunk b − 1 as context: its keys / values for the rest of the run.
                let p = b - 1;
                let cl = CONTEXT_CLOCK;
                let one_minus = 1.0 - cl;
                let vr = g.video_rows(p);
                let v: Vec<f32> = video_final[vr.start * vp..vr.end * vp]
                    .iter()
                    .zip(&video_ctx_noise[vr.start * vp..vr.end * vp])
                    .map(|(x, n)| cl * x + one_minus * n)
                    .collect();
                let a: Vec<f32> = audio_final[p]
                    .iter()
                    .zip(audio_slice(&audio_ctx_noise, na_total, ap, g.audio(p)))
                    .map(|(x, n)| cl * x + one_minus * n)
                    .collect();
                let mods = self.pass_mods(be, tables, &vec![cl; g.rows(p)], &tags_of(p))?;
                let (gv, ga) = (be.upload(&v), be.upload(&a));
                self.forward_pass(
                    be,
                    &ws,
                    PassInput::Media {
                        audio: &ga,
                        audio_rows: AUDIO_CHANNELS * g.audio(p).len(),
                        video: &gv,
                        video_rows: vr.len(),
                    },
                    rope(&chunk_rope[p], rot),
                    &mods,
                    &mut cache,
                    &reads(p),
                    Some(slot_of(p)),
                    None,
                );
            }
            let vr = g.video_rows(b);
            let ar = g.audio(b);
            let (nv, na) = (vr.len(), AUDIO_CHANNELS * ar.len());
            let mut video = video_noise[vr.start * vp..vr.end * vp].to_vec();
            let mut audio = audio_slice(&audio_noise, na_total, ap, ar.clone());
            let read = reads(b);
            for stage in 0..plan.nfe {
                let (sv, sa) = (plan.video_sigmas[stage], plan.audio_sigmas[stage]);
                let (nsv, nsa) = (plan.video_sigmas[stage + 1], plan.audio_sigmas[stage + 1]);
                let clocks: Vec<f32> = (0..na + nv)
                    .map(|i| if i < na { 1.0 - sa } else { 1.0 - sv })
                    .collect();
                let mods = self.pass_mods(be, tables, &clocks, &tags_of(b))?;
                let (gv, ga) = (be.upload(&video), be.upload(&audio));
                self.forward_pass(
                    be,
                    &ws,
                    PassInput::Media {
                        audio: &ga,
                        audio_rows: na,
                        video: &gv,
                        video_rows: nv,
                    },
                    rope(&chunk_rope[b], rot),
                    &mods,
                    &mut cache,
                    &read,
                    None,
                    Some((&video_out, &audio_out)),
                );
                // The fresh noise is drawn while the device runs the pass
                // (the same draws in the same order), then the outputs are read.
                let fresh_v = video_noise_of(
                    noise.draw(&[c_in, g.frames(b).len(), lh, lw])?,
                    g.frames(b).len(),
                );
                let fresh_a =
                    audio_rows_of(&noise.draw(&[AUDIO_CHANNELS, ap, ar.len()])?, ap, ar.len());
                let mut vv = be.download(&video_out);
                vv.truncate(nv * vp);
                let mut av = be.download(&audio_out);
                av.truncate(na * ap);
                let step = |x: &mut [f32], v: &[f32], n: &[f32], sigma: f32, next: f32| {
                    let keep = 1.0 - next;
                    for ((x, &v), &n) in x.iter_mut().zip(v).zip(n) {
                        let clean = *x + sigma * v;
                        *x = keep * clean + next * n;
                    }
                };
                step(&mut video, &vv, &fresh_v, sv, nsv);
                step(&mut audio, &av, &fresh_a, sa, nsa);
                if video.iter().chain(&audio).any(|x| !x.is_finite()) {
                    return Err(Error::Msg(format!(
                        "non-finite latents at chunk {b}, evaluation {stage}"
                    )));
                }
                on(&Evaluation {
                    index: b * plan.nfe + stage,
                    total,
                    chunk: b,
                    stage,
                    secs: t0.elapsed().as_secs_f64(),
                    video: &vv,
                    audio: &av,
                });
                t0 = Instant::now();
            }
            video_final.extend_from_slice(&video);
            audio_final.push(audio);
        }
        debug_assert_eq!(video_final.len(), lt * s * vp);
        let mut audio = Vec::with_capacity(AUDIO_CHANNELS * na_total * ap);
        for ch in 0..AUDIO_CHANNELS {
            for (c, a) in audio_final.iter().enumerate() {
                let n = g.audio(c).len() * ap;
                audio.extend_from_slice(&a[ch * n..(ch + 1) * n]);
            }
        }
        Ok(ChunkOutput {
            video: video_final,
            audio,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_ring_without_clobbering_a_live_chunk() {
        // Every pass's reads exist, and no chunk a later pass reads was
        // overwritten before that pass (the overwrite inside chunk c − 1's
        // own context pass reads c − 3 first, layer by layer).
        let g = ChunkGeometry::new(37, 207, 6).unwrap();
        let mut holder = [None::<usize>; 5];
        for b in 0..g.chunks() {
            if b > 0 {
                let p = b - 1;
                for q in ChunkGeometry::retained(p) {
                    assert_eq!(holder[slot_of(q)], Some(q), "context {p} reads {q}");
                }
                holder[slot_of(p)] = Some(p);
            }
            for q in ChunkGeometry::retained(b) {
                assert_eq!(holder[slot_of(q)], Some(q), "chunk {b} reads {q}");
            }
        }
        let caps = slot_caps(&g, 9, 12);
        assert_eq!(caps[0], 9);
        assert_eq!(caps[1], 12);
        assert_eq!(caps[2], g.rows(0));
        assert_eq!(
            caps[3].max(caps[4]),
            (1..7).map(|c| g.rows(c)).max().unwrap()
        );
        assert_eq!(slot_caps(&g, 9, 0)[1], 0);
    }

    #[test]
    fn clocks_of_the_release() {
        let p = ChunkPlan::new(3, Shifts::H3).unwrap();
        // 1 − σ in f32 for σ = 1, 0.96, 0.857…, 0.6 (0.857… is shared), and 0.999.
        assert_eq!(p.clocks().len(), 5);
        assert_eq!(p.clocks()[0], 0.0);
        assert_eq!(*p.clocks().last().unwrap(), CONTEXT_CLOCK);
    }

    #[test]
    fn audio_rows_transpose() {
        // [2, a=2, n=3] → [2, 3, 2]
        let native: Vec<f32> = (0..12).map(|x| x as f32).collect();
        assert_eq!(
            audio_rows_of(&native, 2, 3),
            [0., 3., 1., 4., 2., 5., 6., 9., 7., 10., 8., 11.]
        );
        let rows = audio_rows_of(&native, 2, 3);
        assert_eq!(
            audio_slice(&rows, 3, 2, 1..3),
            [1., 4., 2., 5., 7., 10., 8., 11.]
        );
    }
}

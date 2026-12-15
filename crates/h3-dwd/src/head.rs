// SPDX-License-Identifier: AGPL-3.0-or-later
//! DWD UltraFrame's pixel head (LakonLab's `DWDPixelHead` with the
//! `SolH3DWDHead` refiner, `dwd_runtime/{dwd_head,sol_h3,minimax_h3_dwd}.py`).
//!
//! At the last sampling step the DiT's final hidden states of the target
//! video rows `h [t·h·w, d]` (DiT tokens, 2×2 latents each) become pixels:
//!
//! 1. `dwd_norm_out`: `LayerNorm(h)·(1 + scale) + shift` (no affine, the
//!    DiT's final-norm eps), `(scale, shift) = linear(silu(t_emb))` at the
//!    video's clock;
//! 2. `feature_expand [4·D, d]`: one DiT token → the 2×2 Sol tokens it
//!    covers (16 pixels each, one per latent frame), feature `(ey·2 + ex)·D
//!    + c` landing on Sol row `(t, 2y + ey, 2x + ex)`;
//! 3. the Sol-H3 decoder's layers on those tokens ([`FastDecoder`], with
//!    each native 5-latent block's global rows = `register_tokens` + one
//!    zero row), its final LayerNorm;
//! 4. `first_frame_proj_out` (one frame) on the first latent of every
//!    native block, `proj_out` (4 frames) on the others;
//! 5. `pixels·std + mean` (Sol's ImageNet-normalised RGB → `[-1, 1]`),
//!    clamped, then `(x + 1) / 2`.
//!
//! Every step is an existing backend op (`layer_norm`, `linear`,
//! `box_rows`, `attention`, `unpatchify`), so the head runs on every backend
//! that runs the fast VAE decoder.

use h3_core::backend::{Act, Backend, BoxRows};
use h3_core::quant::WeightQuant;
use h3_core::timestep::{matvec, silu};
use h3_core::weights::WeightSource;
use h3_core::{Error, Result};
use h3_model::fast_vae::{FastDecoder, FastVaeConfig};
use h3_model::linear::{Linear, load_plain};
use h3_model::vae::Volume;

/// Sol's RGB codec: `[-1, 1] = sol · std + mean` (`sol_h3.COLOR_*`).
pub const COLOR_MEAN: [f32; 3] = [-0.03, -0.088, -0.188];
pub const COLOR_STD: [f32; 3] = [0.458, 0.448, 0.45];
/// A DiT token covers 2×2 Sol tokens (32 pixels against 16).
pub const EXPANSION: usize = 2;
/// Frames of a native block's first latent (`PATCH_T − FRAMES_TO_TRIM`).
pub const FIRST_FRAMES: usize = 1;

/// A source whose keys gain a prefix (the head's tensors live under
/// `dwd_pixel_refiner.` / `dwd_norm_out.` in the adapter).
pub struct Prefixed<'a> {
    pub inner: &'a dyn WeightSource,
    pub prefix: &'a str,
}

impl WeightSource for Prefixed<'_> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.inner.get(&format!("{}{name}", self.prefix), shape)
    }
    fn contains(&self, name: &str) -> bool {
        self.inner.contains(&format!("{}{name}", self.prefix))
    }
    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        self.inner.shape(&format!("{}{name}", self.prefix))
    }
}

pub struct DwdHead<B: Backend> {
    /// DiT width.
    pub hidden: usize,
    /// AdaLN input width (the curve-form rank).
    pub t_dim: usize,
    pub eps: f32,
    /// `dwd_norm_out.linear`, on the host: `[2·hidden, t_dim]` + bias.
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    /// `feature_expand` split by sub-token `(ey·2 + ex)`: each `[D, hidden]`.
    expand: Vec<Linear<B>>,
    pub refiner: FastDecoder<B>,
    first_proj: Linear<B>,
}

/// The refiner's layer count: `blocks.N` of the head's tensors.
pub fn refiner_layers<'a>(names: impl Iterator<Item = &'a str>) -> usize {
    names
        .filter_map(|n| n.strip_prefix("dwd_pixel_refiner.blocks."))
        .filter_map(|r| r.split('.').next()?.parse::<usize>().ok())
        .max()
        .map_or(0, |m| m + 1)
}

impl<B: Backend> DwdHead<B> {
    /// From the adapter's tensors (`src` holds `dwd_norm_out.*` and
    /// `dwd_pixel_refiner.*`). `cfg` is the refiner's geometry
    /// ([`FastVaeConfig::h3`] with the file's layer count for the release);
    /// `eps` the DiT's final-norm eps.
    pub fn load(
        be: &B,
        cfg: FastVaeConfig,
        src: &dyn WeightSource,
        eps: f32,
        quant: WeightQuant,
    ) -> Result<Self> {
        if src.contains("dwd_linear_head.weight")
            || src.contains("first_frame_dwd_linear_head.weight")
        {
            return Err(Error::Weights(
                "DWD linear heads are not supported (nor by the reference)".into(),
            ));
        }
        let shape = src.shape("dwd_norm_out.linear.weight")?;
        if shape.len() != 2 || shape[0] % 2 != 0 {
            return Err(Error::Weights(format!(
                "dwd_norm_out.linear.weight is {shape:?}, expected [2·hidden, t_dim]"
            )));
        }
        Self::load_with_dims(be, cfg, src, shape[0] / 2, shape[1], eps, quant)
    }

    /// [`DwdHead::load`] for a host DiT of width `hidden` and AdaLN input
    /// `t_dim`, without reading shapes (synthetic weights).
    pub fn load_with_dims(
        be: &B,
        cfg: FastVaeConfig,
        src: &dyn WeightSource,
        hidden: usize,
        t_dim: usize,
        eps: f32,
        quant: WeightQuant,
    ) -> Result<Self> {
        let d = cfg.dim();
        let refiner_src = Prefixed {
            inner: src,
            prefix: "dwd_pixel_refiner.",
        };
        let ee = EXPANSION * EXPANSION;
        let fw = refiner_src.get("feature_expand.weight", &[ee * d, hidden])?;
        let fb = refiner_src.get("feature_expand.bias", &[ee * d])?;
        let expand = (0..ee)
            .map(|k| Linear {
                w: be.weight(&fw[k * d * hidden..(k + 1) * d * hidden], d, hidden),
                b: Some(be.upload(&fb[k * d..(k + 1) * d])),
                rows: d,
                cols: hidden,
                lora: None,
            })
            .collect();
        let first_dim = cfg.out_channels * FIRST_FRAMES * cfg.patch * cfg.patch;
        Ok(Self {
            hidden,
            t_dim,
            eps,
            norm_w: src.get("dwd_norm_out.linear.weight", &[2 * hidden, t_dim])?,
            norm_b: src.get("dwd_norm_out.linear.bias", &[2 * hidden])?,
            expand,
            first_proj: load_plain(be, &refiner_src, "first_frame_proj_out", first_dim, d, true)?,
            refiner: FastDecoder::load_layers(be, cfg, &refiner_src, quant)?,
        })
    }

    /// `(scale, shift)` of `dwd_norm_out` for the AdaLN input `t_emb`.
    pub fn modulation(&self, t_emb: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        if t_emb.len() != self.t_dim {
            return Err(Error::Geometry(format!(
                "DWD norm: t_emb of {} values, expected {}",
                t_emb.len(),
                self.t_dim
            )));
        }
        let x = silu(t_emb);
        let y = matvec(&self.norm_w, Some(&self.norm_b), &x);
        Ok((y[..self.hidden].to_vec(), y[self.hidden..].to_vec()))
    }

    /// `dwd_norm_out` of `n` rows of `rows` into a new `[n, hidden]` buffer.
    pub fn norm(&self, be: &B, rows: &B::Buf, n: usize, t_emb: &[f32]) -> Result<B::Buf> {
        let (scale, shift) = self.modulation(t_emb)?;
        let w: Vec<f32> = scale.iter().map(|s| 1.0 + s).collect();
        let out = be.alloc(n * self.hidden);
        be.layer_norm(
            rows,
            n,
            self.hidden,
            Some(&be.upload(&w)),
            Some(&be.upload(&shift)),
            self.eps,
            &out,
        );
        Ok(out)
    }

    /// The Sol token rows (`(t, Y, X)` order on the `(t, 2h, 2w)` grid, then
    /// every native block's global rows) of normed DiT rows `[t·h·w, hidden]`.
    pub fn expand(&self, be: &B, normed: &B::Buf, (t, h, w): (usize, usize, usize)) -> B::Buf {
        let cfg = &self.refiner.cfg;
        let d = cfg.dim();
        let (gh, gw) = (EXPANSION * h, EXPANSION * w);
        let n = t * h * w;
        let g = t.div_ceil(cfg.block) * cfg.globals();
        let x = be.alloc((t * gh * gw + g) * d);
        let tmp = be.alloc(n * d);
        for (k, lin) in self.expand.iter().enumerate() {
            let (ey, ex) = (k / EXPANSION, k % EXPANSION);
            be.linear(normed, 0, n, &lin.w, lin.b.as_ref(), Act::None, &tmp, 0);
            // DiT token (t, y, x) → Sol row (t, 2y + ey, 2x + ex): one 1×1 box
            // per (y, x), stepping 2 on the Sol grid; box row r is the frame.
            let b = BoxRows {
                grid: (t, gh, gw),
                t: (0, t),
                y: (ey, ey + 1),
                x: (ex, ex + 1),
                count: (h, w),
                step: (EXPANSION, EXPANSION),
                heads: 1,
                width: d,
                grid_off: 0,
                grid_head: 0,
                grid_row: 1,
                packed_off: 0,
                packed_win: 1,
                packed_head: 0,
                packed_row: h * w,
            };
            be.box_rows(&x, &tmp, &b, true);
        }
        self.refiner.write_globals(be, &x, t, gh * gw);
        x
    }

    /// Frames in `[0, 1]`, `[3, F, 32h, 32w]` (`F = 4t − 3·⌈t/5⌉`), of the
    /// DiT's final hidden states `rows [t·h·w, hidden]` (the target video's
    /// tokens in `(t, y, x)` order) at the AdaLN input `t_emb`.
    pub fn decode(
        &self,
        be: &B,
        rows: &B::Buf,
        (t, h, w): (usize, usize, usize),
        t_emb: &[f32],
    ) -> Result<Volume> {
        let normed = self.norm(be, rows, t * h * w, t_emb)?;
        let x = self.expand(be, &normed, (t, h, w));
        drop(normed);
        let (gh, gw) = (EXPANSION * h, EXPANSION * w);
        let sol = self.refiner.forward_rows(be, &x, (t, gh, gw))?;
        drop(x);
        self.pixels(be, &sol, (t, gh, gw))
    }

    /// [`DwdHead::decode`]'s stages, downloaded: the normed DiT rows, the
    /// expanded Sol rows (globals included), the refined token rows.
    pub fn decode_stages(
        &self,
        be: &B,
        rows: &B::Buf,
        (t, h, w): (usize, usize, usize),
        t_emb: &[f32],
    ) -> Result<[Vec<f32>; 3]> {
        let normed = self.norm(be, rows, t * h * w, t_emb)?;
        let x = self.expand(be, &normed, (t, h, w));
        let xs = be.download(&x);
        let sol = self
            .refiner
            .forward_rows(be, &x, (t, EXPANSION * h, EXPANSION * w))?;
        Ok([be.download(&normed), xs, be.download(&sol)])
    }

    /// The projections and colour codec of the refined Sol rows.
    fn pixels(&self, be: &B, sol: &B::Buf, (t, gh, gw): (usize, usize, usize)) -> Result<Volume> {
        let cfg = &self.refiner.cfg;
        let (ps, pt, oc) = (cfg.patch, cfg.patch_t, cfg.out_channels);
        let hw = gh * gw;
        let (ph, pw) = (gh * ps, gw * ps);
        let mut parts = Vec::new();
        for i in 0..t.div_ceil(cfg.block) {
            let (lo, hi) = (i * cfg.block, ((i + 1) * cfg.block).min(t));
            for (proj, first, frames, n) in [
                (&self.first_proj, lo, FIRST_FRAMES, 1),
                (self.refiner.proj_out(), lo + 1, pt, hi - lo - 1),
            ] {
                if n == 0 {
                    continue;
                }
                let rows = n * hw;
                let out = be.alloc(rows * proj.rows);
                be.linear(
                    sol,
                    first * hw,
                    rows,
                    &proj.w,
                    proj.b.as_ref(),
                    Act::None,
                    &out,
                    0,
                );
                let f = n * frames;
                let pix = be.alloc(oc * f * ph * pw);
                be.unpatchify(&out, 0, proj.rows, 0, oc, f, ph, pw, (frames, ps, ps), &pix);
                let mut v = Volume::from_data(oc, f, ph, pw, be.download(&pix));
                let plane = f * ph * pw;
                for (c, ch) in v.data.chunks_exact_mut(plane).enumerate() {
                    let (m, s) = (COLOR_MEAN[c % 3], COLOR_STD[c % 3]);
                    for p in ch {
                        *p = ((*p * s + m).clamp(-1.0, 1.0) + 1.0) * 0.5;
                    }
                }
                parts.push(v);
            }
        }
        Ok(Volume::cat_t(&parts))
    }
}

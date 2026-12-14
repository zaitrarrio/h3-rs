//! `h3 vae-roundtrip`: encode a video with the H3 VAE, then decode the same
//! latents with the released decoder and any of: other dense VAEs' decoders
//! (`--vae-dir`, e.g. LynnReal), released replacement decoders
//! (`--release-decoder`: INT8 ConvRot, NVFP4), the fast (Sol-H3) one and
//! TAEH3, timing each and reporting PSNR against the input and against the
//! released decoder. Each decoder prints one `decoder NAME …` line.

use crate::media;
use anyhow::{Result, bail};
use h3_core::{
    Backend,
    config::{TaeH3Config, VideoVaeConfig},
    quant::WeightQuant,
    weights::SafetensorsDir,
};
use h3_model::{
    fast_vae::FastDecoder,
    taeh3::TaeH3,
    vae::{Posterior, Tiling, VideoVae, Volume},
};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct Args {
    pub model_dir: PathBuf,
    pub input: PathBuf,
    pub fast_vae: Option<PathBuf>,
    pub frames: Option<usize>,
    pub tiling: Option<Tiling>,
    pub decoder_weights: WeightQuant,
    pub skip_base: bool,
    pub repeat: usize,
    pub out_dir: Option<PathBuf>,
    /// Other dense VAEs (a `vae/` directory with its `config.json`).
    pub vae_dirs: Vec<PathBuf>,
    /// Released replacement decoder files (or directories holding one).
    pub release_decoders: Vec<PathBuf>,
    pub tae: Option<PathBuf>,
}

/// A file-system-safe name from a path's last two components.
fn label(p: &Path) -> String {
    let parts: Vec<String> = p
        .components()
        .rev()
        .take(2)
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    parts
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("-")
        .replace(".safetensors", "")
}

/// TAEH3 over normalised latents, 5 latent frames a chunk (the pipeline's
/// preview decode), as a `[3, T, H, W]` volume in `[0, 1]`.
fn tae_decode<B: Backend>(be: &B, tae: &TaeH3<B>, zn: &Volume) -> Volume {
    let mut st = tae.state();
    let plane = zn.h * zn.w;
    let mut chunks = Vec::new();
    let mut f0 = 0;
    while f0 < zn.t {
        let n = 5.min(zn.t - f0);
        let mut z = Vec::with_capacity(n * zn.c * plane);
        for f in f0..f0 + n {
            for ch in 0..zn.c {
                z.extend_from_slice(&zn.data[(ch * zn.t + f) * plane..][..plane]);
            }
        }
        let fr = tae.decode_chunk(be, &mut st, &z, n, zn.h, zn.w);
        let px = fr.width * fr.height;
        let mut v = Volume::zeros(3, fr.frames, fr.height, fr.width);
        for f in 0..fr.frames {
            for ch in 0..3 {
                v.data[(ch * fr.frames + f) * px..][..px]
                    .copy_from_slice(&fr.data[(f * 3 + ch) * px..][..px]);
            }
        }
        chunks.push(v);
        f0 += n;
    }
    Volume::cat_t(&chunks)
}

/// PSNR (dB) over `[0, 1]` values of the frames both clips have.
fn psnr(a: &Volume, b: &Volume) -> f64 {
    let t = a.t.min(b.t);
    let (mut se, mut n) = (0.0f64, 0usize);
    for c in 0..a.c.min(b.c) {
        for f in 0..t {
            let (oa, ob) = ((c * a.t + f) * a.h * a.w, (c * b.t + f) * b.h * b.w);
            for i in 0..a.h * a.w {
                let d = (a.data[oa + i] - b.data[ob + i]) as f64;
                se += d * d;
            }
            n += a.h * a.w;
        }
    }
    10.0 * (1.0 / (se / n.max(1) as f64).max(1e-20)).log10()
}

fn write(dir: &Path, name: &str, v: &Volume) -> Result<()> {
    let px = v.h * v.w;
    let mut rgb = vec![0u8; v.t * px * 3];
    for f in 0..v.t {
        for i in 0..px {
            for c in 0..3 {
                let x = v.data[(c * v.t + f) * px + i];
                rgb[(f * px + i) * 3 + c] = (x.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    let p = dir.join(format!("{name}.y4m"));
    media::write_y4m(&p, v.t, v.w, v.h, &rgb, h3_core::packing::FPS as u32)?;
    eprintln!("wrote {}", p.display());
    Ok(())
}

fn decode_all<B: Backend>(
    vae: &VideoVae<B>,
    be: &B,
    z: &Volume,
    tiling: Option<Tiling>,
) -> Result<(Volume, f64)> {
    let t0 = Instant::now();
    let mut parts = Vec::new();
    vae.decode(be, z, tiling, &mut |v| parts.push(v.clone()))?;
    Ok((Volume::cat_t(&parts), t0.elapsed().as_secs_f64()))
}

/// `H3_PROFILE=1`: the backend's op table since the last one (all decodes of
/// a `--repeat`), then cleared.
fn profile<B: Backend>(be: &B, what: &str) {
    if let Some(r) = be.profile_report() {
        eprintln!("== profile: {what}\n{r}");
        be.profile_reset();
    }
}

pub fn run<B: Backend>(be: &B, a: &Args) -> Result<()> {
    let (frames, _) = media::read_frames(&a.input)?;
    let n = a.frames.map_or(frames.len(), |f| f.min(frames.len()));
    if n == 0 {
        bail!("{}: no frames", a.input.display());
    }
    let (w, h) = (frames[0].width, frames[0].height);
    if w % 16 != 0 || h % 16 != 0 {
        bail!("{w}×{h}: the VAE needs multiples of 16");
    }
    let mut px = Volume::zeros(3, n, h, w);
    for (f, im) in frames[..n].iter().enumerate() {
        for i in 0..w * h {
            for c in 0..3 {
                px.data[(c * n + f) * w * h + i] = im.rgb[i * 3 + c] as f32 / 255.0;
            }
        }
    }
    let t0 = Instant::now();
    let mut vae = VideoVae::load_with(
        be,
        VideoVaeConfig::h3(),
        &SafetensorsDir::open(&a.model_dir.join("vae"))?,
        true,
        !a.skip_base,
        a.decoder_weights,
    )?;
    eprintln!("vae load {:.1}s", t0.elapsed().as_secs_f64());
    let t0 = Instant::now();
    let m = vae.encode_pixels(be, &px, a.tiling)?;
    profile(be, "encoder");
    let z = Posterior::from_moments(&m).mode();
    eprintln!(
        "encode {n} frames {w}x{h} -> latents {}x{}x{} in {:.2}s",
        z.t,
        z.h,
        z.w,
        t0.elapsed().as_secs_f64()
    );
    let base = if a.skip_base {
        None
    } else {
        let mut out = None;
        for r in 0..a.repeat.max(1) {
            let (v, s) = decode_all(&vae, be, &z, a.tiling)?;
            eprintln!("base decode {r}: {} frames in {s:.2}s", v.t);
            out = Some(v);
        }
        let v = out.unwrap();
        profile(be, "released decoder");
        eprintln!("base vs input: {:.2} dB", psnr(&v, &px));
        Some(v)
    };
    let report = |name: &str, v: &Volume, secs: &[f64], mem: Option<usize>| -> Result<()> {
        let pin = psnr(v, &px);
        let pb = base.as_ref().map(|b| psnr(v, b));
        println!(
            "decoder {name}: {} frames {}x{} in {} s; vs input {pin:.2} dB{}{}",
            v.t,
            v.w,
            v.h,
            secs.iter()
                .map(|s| format!("{s:.2}"))
                .collect::<Vec<_>>()
                .join(" / "),
            pb.map_or(String::new(), |p| format!("; vs released {p:.2} dB")),
            mem.map_or(String::new(), |m| format!(
                "; {:.2} GB more device memory in use than before the first",
                m as f64 / (1u64 << 30) as f64
            )),
        );
        if let Some(d) = &a.out_dir {
            write(d, name, v)?;
        }
        Ok(())
    };
    let free0 = be.memory_free();
    let mem = |be: &B| {
        free0
            .zip(be.memory_free())
            .map(|(a, b)| a.saturating_sub(b))
    };
    if let Some(b) = &base {
        report("released", b, &[], None)?;
    }
    let repeat = |f: &mut dyn FnMut() -> Result<Volume>| -> Result<(Volume, Vec<f64>)> {
        let mut secs = Vec::new();
        let mut out = None;
        for _ in 0..a.repeat.max(1) {
            let t0 = Instant::now();
            out = Some(f()?);
            secs.push(t0.elapsed().as_secs_f64());
        }
        Ok((out.unwrap(), secs))
    };
    let dense_src = SafetensorsDir::open(&a.model_dir.join("vae"))?;
    vae.decoder = None;
    for d in &a.vae_dirs {
        let cfg = match std::fs::read(d.join("config.json")) {
            Ok(b) => VideoVaeConfig::from_json(&serde_json::from_slice(&b)?)?,
            Err(_) => VideoVaeConfig::h3(),
        };
        let t0 = Instant::now();
        let other = VideoVae::load_with(
            be,
            cfg,
            &SafetensorsDir::open(d)?,
            false,
            true,
            a.decoder_weights,
        )?;
        eprintln!("{} load {:.1}s", d.display(), t0.elapsed().as_secs_f64());
        let (v, secs) = repeat(&mut || Ok(decode_all(&other, be, &z, a.tiling)?.0))?;
        profile(be, &d.display().to_string());
        let name = format!("dense-{}-{}l", label(d), other.cfg.decoder_layers);
        report(&name, &v, &secs, mem(be))?;
    }
    for p in &a.release_decoders {
        let file = crate::release_decoder_file(p)?;
        let t0 = Instant::now();
        // The INT8 overlay's own dense VAE (the folder it ships in) gives
        // `post_quant_conv` when it has one; else the model's.
        let beside = file
            .parent()
            .and_then(|d| SafetensorsDir::open(d).ok())
            .filter(|d| d.names().any(|n| n.starts_with("post_quant_conv")));
        let dense: &SafetensorsDir = beside.as_ref().unwrap_or(&dense_src);
        vae.load_release_decoder(be, &SafetensorsDir::open(&file)?, dense)?;
        let kind = vae.decoder.as_ref().map_or("?", |d| d.kind);
        eprintln!(
            "{} ({kind}, {} blocks) load {:.1}s",
            file.display(),
            vae.cfg.decoder_layers,
            t0.elapsed().as_secs_f64()
        );
        let (v, secs) = repeat(&mut || Ok(decode_all(&vae, be, &z, a.tiling)?.0))?;
        profile(be, kind);
        let name = format!("{kind}-{}l", vae.cfg.decoder_layers);
        report(&name, &v, &secs, mem(be))?;
        vae.decoder = None;
    }
    if let Some(p) = &a.fast_vae {
        let t0 = Instant::now();
        vae.fast = Some(FastDecoder::open(be, p, a.decoder_weights)?);
        eprintln!("fast vae load {:.1}s", t0.elapsed().as_secs_f64());
        let (v, secs) = repeat(&mut || Ok(decode_all(&vae, be, &z, None)?.0))?;
        profile(be, "fast decoder");
        report("fast", &v, &secs, mem(be))?;
        vae.fast = None;
    }
    if let Some(p) = &a.tae {
        let tae = TaeH3::load(be, TaeH3Config::taeh3(), &SafetensorsDir::open(p)?)?;
        let mut zn = z.clone();
        vae.normalize_latents(&mut zn);
        let (v, secs) = repeat(&mut || Ok(tae_decode(be, &tae, &zn)))?;
        profile(be, "taeh3");
        report("taeh3", &v, &secs, mem(be))?;
    }
    Ok(())
}

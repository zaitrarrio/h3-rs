//! `h3 ultraframe` (feature `dwd`): DWD UltraFrame through the AGPL
//! `h3-dwd` crate. A binary built with this feature is AGPL-3.0-or-later.

use crate::{AttnArgs, AttnKind, encoder, gallery, media};
use anyhow::{Context, Result, anyhow, bail};
use h3_core::backend::Backend;
use h3_core::config::{AudioVaeConfig, H3Config, UpscalerConfig};
use h3_core::lora::Adapter;
use h3_core::packing;
use h3_core::weights::{ADALN_TABLE_KEY, ComfySource, SafetensorsDir, WeightSource};
use h3_dwd::head::{DwdHead, refiner_layers};
use h3_dwd::pipeline::{Job, UltraFrame, clocks};
use h3_dwd::sampler::Mode;
use h3_dwd::source::DwdSource;
use h3_model::audio_vae::AudioVae;
use h3_model::dit::{Attention, H3Dit, LoadOptions};
use h3_model::fast_vae::FastVaeConfig;
use h3_model::pipeline::{Event, Pipeline};
use h3_model::upscaler::Upscaler;
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
pub struct UltraframeArgs {
    /// The base: ComfyUI's single-file MiniMax H3 Ref2VA
    /// (`minimax_h3_ref2va_pruned_bf16.safetensors`, Comfy-Org/MiniMax-H3),
    /// the model the adapter was trained on.
    #[arg(long)]
    base: PathBuf,
    /// `DWD_Ultraframe.safetensors` (Relic-Studios/DWD-UltraFrame).
    #[arg(long)]
    adapter: PathBuf,
    /// The latent upscaler between the stages (`h3_upscaler_lms_v0.1.safetensors`).
    #[arg(long)]
    upscaler: PathBuf,
    /// The MiniMaxAI/MiniMax-H3 download (text encoder, tokenizer, audio VAE).
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, required_unless_present = "embeds")]
    prompt: Option<String>,
    #[arg(long)]
    embeds: Option<PathBuf>,
    /// fast (2+1 steps), cinema (3+1), draft (1+1).
    #[arg(long, default_value = "fast")]
    mode: String,
    /// Stage-1 canvas WxH (the pack's portrait 2K preset: 768x1344).
    #[arg(long, default_value = "768x1344")]
    low: String,
    /// Output canvas WxH.
    #[arg(long, default_value = "1440x2560")]
    high: String,
    /// `17k + 5` frames.
    #[arg(long, default_value_t = 124)]
    frames: usize,
    /// The LoRA pairs' strength (the full-weight replacements always apply).
    #[arg(long, default_value_t = 1.0)]
    strength: f32,
    #[arg(long, default_value_t = 1007)]
    seed: u64,
    #[command(flatten)]
    attn: AttnArgs,
    #[command(flatten)]
    enc: encoder::EncoderArgs,
    #[arg(long, default_value = "out-ultraframe.y4m")]
    out: PathBuf,
}

fn canvas(s: &str) -> Result<(usize, usize)> {
    let (w, h) = s
        .split_once('x')
        .ok_or_else(|| anyhow!("canvas `{s}`: expected WxH"))?;
    Ok((w.parse()?, h.parse()?))
}

pub fn run<B: Backend>(be: &B, a: &UltraframeArgs) -> Result<()> {
    let mode = Mode::by_name(&a.mode)?;
    println!("{}", be.name());
    let t0 = std::time::Instant::now();
    let raw = SafetensorsDir::open(&a.base)?;
    if !ComfySource::detect(&raw) {
        bail!(
            "{}: not a ComfyUI single-file H3 checkpoint (the adapter patches ComfyUI's pruned Ref2VA)",
            a.base.display()
        );
    }
    let base = ComfySource { inner: raw };
    let adapter_file = SafetensorsDir::open(&a.adapter)?;
    let src = DwdSource {
        base: &base,
        adapter: &adapter_file,
    };
    let unknown = src.unknown_keys();
    if !unknown.is_empty() {
        bail!(
            "{} adapter tensors match nothing in the base, e.g. {:?}",
            unknown.len(),
            &unknown[..unknown.len().min(3)]
        );
    }
    let table = base.shape(ADALN_TABLE_KEY).with_context(|| {
        format!(
            "{}: no `{ADALN_TABLE_KEY}` (curve-form AdaLN)",
            a.base.display()
        )
    })?;
    let cfg = H3Config {
        adaln_rank: Some(table[1]),
        ..H3Config::h3()
    };
    let adapters = vec![Adapter::open_comfy(&a.adapter, a.strength)?];
    let dit = H3Dit::load(
        be,
        cfg.clone(),
        &src,
        &LoadOptions {
            quant: a.attn.weights,
            stream_blocks: a.attn.stream_blocks,
        },
        &adapters,
    )?;
    let layers = refiner_layers(adapter_file.names());
    let head = DwdHead::load(
        be,
        FastVaeConfig {
            latent: 0,
            layers,
            ..FastVaeConfig::h3()
        },
        &adapter_file,
        cfg.final_norm_eps,
        a.attn.decoder_weights,
    )?;
    let audio_vae = AudioVae::load(
        be,
        AudioVaeConfig::h3(),
        &SafetensorsDir::open(&a.model_dir.join("audio_vae"))?,
        false,
        true,
    )?;
    let upscaler = Upscaler::load(
        be,
        UpscalerConfig::regen_2k(),
        &SafetensorsDir::open(&a.upscaler)?,
    )?;
    let uf = UltraFrame {
        pipe: Pipeline {
            dit,
            vae: None,
            audio_vae: Some(audio_vae),
            tae: None,
        },
        head,
        upscaler,
    };
    be.sync();
    println!(
        "load {:.1}s (DWD head: {layers} Sol layers)",
        t0.elapsed().as_secs_f64()
    );

    let prompt = match (&a.prompt, &a.embeds) {
        (_, Some(p)) => gallery::load_prompt(p, cfg.text_dim)?,
        (Some(p), _) => crate::encode_text_cached(be, &a.model_dir, &a.enc, p, cfg.text_dim)?,
        _ => bail!("give --prompt or --embeds"),
    };
    let t1 = std::time::Instant::now();
    // One table pass for both stages.
    let tables = uf
        .pipe
        .dit
        .adaln_tables(be, &src, &adapters, &clocks(&mode), None)?;
    println!("adaln tables {:.1}s", t1.elapsed().as_secs_f64());
    let attention = match a.attn.attention {
        AttnKind::Vsa => Attention::Vsa {
            sparsity: a.attn.vsa_sparsity.unwrap_or(0.8),
            tile: 64,
            ref_sparsity: 0.9,
            qk8: a.attn.vsa_qk8 || a.attn.pv8,
            pv8: a.attn.pv8,
        },
        _ => Attention::Dense {
            qk8: a.attn.vsa_qk8 || a.attn.pv8,
            pv8: a.attn.pv8,
        },
    };
    let job = Job {
        prompt,
        low: canvas(&a.low)?,
        high: canvas(&a.high)?,
        frames: a.frames,
        seed: a.seed,
        mode,
        attention,
        ffn_chunk: a.attn.ffn_chunk.unwrap_or(usize::MAX),
    };
    let t2 = std::time::Instant::now();
    let clip = uf.run(be, &src, &adapters, Some(&tables), &job, &mut |ev| {
        if let Event::Step { index, total, secs } = ev {
            eprintln!("step {}/{total} {secs:.2}s", index + 1);
        }
    })?;
    println!(
        "ultraframe {}: total {:.1}s  stage 1 {:?}  upscale {:.1}s  stage 2 {:?}  head {:.1}s  audio {:.1}s",
        mode.name,
        t2.elapsed().as_secs_f64(),
        clip.stage1.steps_s,
        clip.upscale_s,
        clip.stage2.steps_s,
        clip.head_s,
        clip.stage2.audio_s
    );
    write(&a.out, &clip)
}

fn write(out: &Path, clip: &h3_dwd::Clip) -> Result<()> {
    let v = &clip.video;
    let plane = v.t * v.h * v.w;
    let mut rgb = vec![0u8; plane * 3];
    for (i, px) in rgb.chunks_exact_mut(3).enumerate() {
        for c in 0..3 {
            px[c] = (v.data[c * plane + i] * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    media::write_y4m(out, v.t, v.w, v.h, &rgb, packing::FPS as u32)?;
    let wav = out.with_extension("wav");
    if let Some(a) = &clip.audio {
        media::write_wav(&wav, a, clip.sample_rate as u32)?;
    }
    println!(
        "wrote {} ({} frames {}x{}) and {}",
        out.display(),
        v.t,
        v.w,
        v.h,
        wav.display()
    );
    Ok(())
}

pub fn check<B: Backend>(be: &B, kind: crate::BackendKind, tol: Option<f32>) -> Result<()> {
    use crate::BackendKind as K;
    let tol = tol.unwrap_or(match kind {
        K::Cpu => 1e-5,
        K::Wgpu => 1e-2,
        _ => 3e-2,
    });
    println!("{}", be.name());
    let cases = h3_dwd::check::run(be, tol)?;
    let bad = cases.iter().filter(|c| !c.ok()).count();
    for c in &cases {
        println!(
            "{} {:<52} {:.2e} (tol {:.0e})",
            if c.ok() { "ok  " } else { "FAIL" },
            c.name,
            c.err,
            c.tol
        );
    }
    println!("{} / {} DWD checks passed", cases.len() - bad, cases.len());
    if bad > 0 {
        bail!("{bad} DWD checks failed");
    }
    Ok(())
}

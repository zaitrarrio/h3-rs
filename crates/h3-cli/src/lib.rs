//! The parts of the `h3` command that other programs reuse: backend
//! selection ([`BackendKind`], [`resolve`], [`with_backend`]), the attention
//! and decoder flags ([`AttnArgs`]), the text encoder and its prompt cache
//! ([`encoder`], [`gallery`], [`encode_text_cached`]) and the output writers
//! ([`media`]). The `h3` binary is built on it; a separate tool that runs an
//! H3 pipeline of its own links it instead of copying these pieces.

use anyhow::{Result, anyhow, bail};
use clap::ValueEnum;
use h3_core::{
    Backend, config::Qwen3VlConfig, quant::WeightQuant, variant::Variant, weights::SafetensorsDir,
};
use h3_model::{Attention, pipeline::Prompt, vae::VideoVae};
use std::path::{Path, PathBuf};

pub mod encoder;
pub mod gallery;
pub mod media;

/// Code to run on whichever backend [`with_backend`] opens: the body of a
/// command, generic over the backend type.
pub trait OnBackend {
    type Out;
    fn run<B: Backend>(self, be: &B, kind: BackendKind) -> Result<Self::Out>;
}

/// Open the backend `kind` names ([`resolve`]d first: `Auto` takes CUDA when
/// built in and a device answers, else WebGPU, else the CPU) and run `f` on
/// it. A backend this build lacks is an error naming the feature to build
/// with; an explicit backend never falls back.
pub fn with_backend<F: OnBackend>(kind: BackendKind, f: F) -> Result<F::Out> {
    let kind = resolve(kind);
    match kind {
        BackendKind::Auto => unreachable!(),
        BackendKind::Cpu => f.run(&h3_cpu::Cpu, kind),
        BackendKind::Wgpu => {
            #[cfg(feature = "wgpu")]
            {
                let be = h3_wgpu::Wgpu::new().map_err(|e| anyhow!("{e}"))?;
                if be.is_software() && !allow_software() {
                    bail!(
                        "WebGPU found only a software rasterizer ({}): the GPU's Vulkan/DX12/Metal driver did not load. \
                         Fix the driver, or set H3_ALLOW_SOFTWARE=1 to run on the CPU rasterizer anyway",
                        be.adapter_info().name
                    );
                }
                f.run(&be, kind)
            }
            #[cfg(not(feature = "wgpu"))]
            {
                bail!("built without WebGPU: cargo build --release --features wgpu")
            }
        }
        BackendKind::Cuda => {
            #[cfg(any(feature = "cuda", feature = "cuda-13"))]
            {
                f.run(&h3_cuda::Cuda::new(0).map_err(|e| anyhow!("{e}"))?, kind)
            }
            #[cfg(not(any(feature = "cuda", feature = "cuda-13")))]
            {
                bail!("built without CUDA: cargo build --release --features cuda")
            }
        }
        BackendKind::Metal => {
            #[cfg(feature = "metal")]
            {
                f.run(&h3_metal::Metal::new().map_err(|e| anyhow!("{e}"))?, kind)
            }
            #[cfg(not(feature = "metal"))]
            {
                bail!("built without Metal: cargo build --release --features metal (macOS only)")
            }
        }
        BackendKind::Tpu => {
            #[cfg(feature = "tpu")]
            {
                f.run(&h3_tpu::Tpu::new().map_err(|e| anyhow!("{e}"))?, kind)
            }
            #[cfg(not(feature = "tpu"))]
            {
                bail!("built without the TPU backend: cargo build --release --features tpu")
            }
        }
    }
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Debug)]
pub enum BackendKind {
    /// CUDA when built in and a device is present, else WebGPU.
    Auto,
    Cpu,
    Wgpu,
    Cuda,
    /// Native Apple Metal (macOS only; explicit selection only — Auto
    /// never picks it until `h3 check --backend metal` passes on Apple
    /// Silicon hardware; so far only a virtual Mac).
    Metal,
    /// Google TPU through the PJRT plugin (`libtpu.so`; `H3_TPU_PLUGIN`).
    /// Explicit selection only: Auto never picks it.
    Tpu,
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
pub enum AttnKind {
    /// The variant's own choice: VSA on FastH3 checkpoints, dense on the base.
    Auto,
    Dense,
    Vsa,
}

#[derive(clap::Args, Clone)]
pub struct AttnArgs {
    #[arg(long, value_enum, default_value_t = AttnKind::Auto)]
    pub attention: AttnKind,
    /// Override the VSA sparsity (the variant's contract sets it otherwise).
    #[arg(long)]
    pub vsa_sparsity: Option<f64>,
    /// Steps run dense before VSA starts.
    #[arg(long, default_value_t = 0)]
    pub dense_first_steps: usize,
    /// INT8 Q·Kᵀ (SageAttention's recipe; int8 tensor cores on CUDA) in the VSA fine stage and in dense attention.
    #[arg(long, visible_alias = "qk8", default_value_t = false)]
    pub vsa_qk8: bool,
    /// FP8 P·V as well (SageAttention2's recipe), in dense attention and in the VSA fine stage (implies --qk8; fp8 tensor cores on sm_89+).
    #[arg(long, default_value_t = false)]
    pub pv8: bool,
    /// Block linears on the device: native (bf16 / f16) | int8 | int4[-hqq][-gN][-ffn] | nvfp4.
    #[arg(long, default_value = "native")]
    pub weights: WeightQuant,
    /// Keep the block weights in host memory and upload them per step (small GPUs).
    #[arg(long, default_value_t = false)]
    pub stream_blocks: bool,
    /// The video decoder's block linears: native | mxfp8 (FP8 tensor cores on sm_100+) | int8.
    #[arg(long, default_value = "native")]
    pub decoder_weights: WeightQuant,
    /// Decode with the fast (Sol-H3) VAE decoder instead of the released one: its `.safetensors` file or the Open-H3-Regenerate-2K tree (`vae_fast/`). Its block linears follow --decoder-weights.
    #[arg(long)]
    pub fast_vae: Option<PathBuf>,
    /// Decode with a released replacement decoder instead of the VAE's own:
    /// FastVideo's INT8 ConvRot LynnReal decoder
    /// (`vae/minimax_h3_video_vae_int8_convrot.safetensors` of the FastH3 Trim
    /// / QAD-v2 releases) or an NVFP4 decoder (`vae_decoder_nvfp4{,_fast}/
    /// decoder-nvfp4.safetensors` of FastH3-Omni-NVFP4-QAD); a directory
    /// holding one of them works too. The VAE's `post_quant_conv` comes from
    /// the dense VAE when the file has none.
    #[arg(long)]
    pub vae_decoder: Option<PathBuf>,
    /// Tokens per FFN chunk (default: all).
    #[arg(long)]
    pub ffn_chunk: Option<usize>,
}

/// A released decoder file, or the one a directory holds.
pub fn release_decoder_file(p: &Path) -> Result<PathBuf> {
    if !p.is_dir() {
        return Ok(p.to_path_buf());
    }
    [
        "decoder-nvfp4.safetensors",
        h3_core::weights::INT8_CONVROT_FILE,
    ]
    .iter()
    .map(|f| p.join(f))
    .find(|f| f.is_file())
    .ok_or_else(|| anyhow!("no released decoder file in {}", p.display()))
}

impl AttnArgs {
    /// `--fast-vae`: load the fast decoder into `vae` (not for a TAE preview).
    pub fn attach_fast_vae<B: Backend>(
        &self,
        be: &B,
        vae: &mut VideoVae<B>,
        preview: bool,
    ) -> Result<()> {
        if let (Some(p), false) = (&self.fast_vae, preview) {
            let t0 = std::time::Instant::now();
            vae.fast = Some(h3_model::fast_vae::FastDecoder::open(
                be,
                p,
                self.decoder_weights,
            )?);
            eprintln!(
                "fast VAE decoder: {} in {:.1}s",
                p.display(),
                t0.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    /// Whether the VAE's own decoder is replaced (`--fast-vae`,
    /// `--vae-decoder`) or not needed (a TAE preview).
    pub fn own_decoder(&self, preview: bool) -> bool {
        !preview && self.fast_vae.is_none() && self.vae_decoder.is_none()
    }

    /// `--vae-decoder`: load the released decoder into `vae` (not for a
    /// TAE preview); `dense` is the VAE it belongs to.
    pub fn attach_release_decoder<B: Backend>(
        &self,
        be: &B,
        vae: &mut VideoVae<B>,
        dense: &SafetensorsDir,
        preview: bool,
    ) -> Result<()> {
        if let (Some(p), false) = (&self.vae_decoder, preview) {
            if self.fast_vae.is_some() {
                bail!("--vae-decoder and --fast-vae are two decoders; give one");
            }
            let t0 = std::time::Instant::now();
            let file = release_decoder_file(p)?;
            vae.load_release_decoder(be, &SafetensorsDir::open(&file)?, dense)?;
            eprintln!(
                "VAE decoder: {} ({}, {} blocks) in {:.1}s",
                file.display(),
                vae.decoder.as_ref().map_or("?", |d| d.kind),
                vae.cfg.decoder_layers,
                t0.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    pub fn attention(&self, v: &Variant) -> Attention {
        match (self.attention, v.vsa) {
            (AttnKind::Dense, _) | (AttnKind::Auto, None) => Attention::Dense {
                qk8: self.vsa_qk8 || self.pv8,
                pv8: self.pv8,
            },
            (AttnKind::Vsa, None) => Attention::Vsa {
                sparsity: self.vsa_sparsity.unwrap_or(0.8),
                tile: 64,
                ref_sparsity: 0.9,
                qk8: self.vsa_qk8 || self.pv8,
                pv8: self.pv8,
            },
            (_, Some(p)) => Attention::Vsa {
                sparsity: self.vsa_sparsity.unwrap_or(p.sparsity),
                tile: p.tile,
                ref_sparsity: p
                    .ref_keep_rate
                    .map_or(self.vsa_sparsity.unwrap_or(p.sparsity), |k| 1.0 - k),
                qk8: self.vsa_qk8 || self.pv8,
                pv8: self.pv8,
            },
        }
    }
}

#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub fn allow_software() -> bool {
    std::env::var("H3_ALLOW_SOFTWARE").is_ok_and(|v| v == "1")
        || ALLOW_SW.load(std::sync::atomic::Ordering::Relaxed)
}

pub static ALLOW_SW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn resolve(kind: BackendKind) -> BackendKind {
    if kind != BackendKind::Auto {
        return kind;
    }
    #[cfg(any(feature = "cuda", feature = "cuda-13"))]
    if h3_cuda::Cuda::new(0).is_ok() {
        return BackendKind::Cuda;
    }
    #[cfg(feature = "wgpu")]
    {
        return BackendKind::Wgpu;
    }
    #[allow(unreachable_code)]
    BackendKind::Cpu
}

pub fn tokenizer_path(model_dir: &Path) -> Result<PathBuf> {
    ["tokenizer/tokenizer.json", "processor/tokenizer.json"]
        .iter()
        .map(|p| model_dir.join(p))
        .find(|p| p.is_file())
        .ok_or_else(|| anyhow!("no tokenizer.json under {}", model_dir.display()))
}

pub fn open_conditioner<B: Backend>(
    be: &B,
    model_dir: &Path,
    placement: h3_text::Placement,
    enc: &encoder::EncoderArgs,
    vision: bool,
) -> Result<h3_text::Conditioner<B>> {
    let tok = tokenizer_path(model_dir)?;
    let t0 = std::time::Instant::now();
    let weights = enc.encoder_weights.weights();
    let tree = enc.quant_tree(model_dir);
    let c = h3_text::Conditioner::open(
        be,
        &tok,
        &enc.text_dir(model_dir),
        Qwen3VlConfig::h3(),
        placement,
        weights,
        tree.as_deref(),
        vision,
    )?;
    eprintln!(
        "text encoder: {placement:?}, {weights:?}{}, opened in {:.1}s",
        tree.map_or(String::new(), |t| format!(" from {}", t.display())),
        t0.elapsed().as_secs_f64()
    );
    Ok(c)
}

/// A one-prompt text encode through the prompt cache (when given): a hit
/// skips the conditioner entirely.
pub fn encode_text_cached<B: Backend>(
    be: &B,
    model_dir: &Path,
    enc: &encoder::EncoderArgs,
    prompt: &str,
    text_dim: usize,
) -> Result<Prompt> {
    let cache = match &enc.prompt_cache {
        Some(d) => Some(encoder::PromptCache::new(
            Some(d.clone()),
            encoder::identity(
                &enc.text_dir(model_dir),
                &tokenizer_path(model_dir)?,
                enc.encoder_weights,
            )?,
            text_dim,
        )?),
        None => None,
    };
    if let Some(p) = cache.as_ref().and_then(|c| c.get(prompt)) {
        eprintln!("prompt: from the cache");
        return Ok(p);
    }
    let mode = enc.encoder.unwrap_or(encoder::EncoderMode::Auto);
    if mode == encoder::EncoderMode::None {
        bail!("--encoder none and the prompt is not in the cache");
    }
    let placement = encoder::choose(
        be,
        &enc.text_dir(model_dir),
        mode,
        enc.encoder_weights,
        false,
    )?;
    let p = open_conditioner(be, model_dir, placement, enc, false)?.encode_text(be, prompt)?;
    if let Some(c) = &cache {
        c.put(prompt, &p)?;
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Name;
    impl OnBackend for Name {
        type Out = BackendKind;
        fn run<B: Backend>(self, _be: &B, kind: BackendKind) -> Result<BackendKind> {
            Ok(kind)
        }
    }

    #[test]
    fn with_backend_runs_the_body_on_the_cpu() {
        assert_eq!(
            with_backend(BackendKind::Cpu, Name).unwrap(),
            BackendKind::Cpu
        );
    }

    #[test]
    fn an_explicit_backend_resolves_to_itself() {
        for k in [
            BackendKind::Cpu,
            BackendKind::Wgpu,
            BackendKind::Cuda,
            BackendKind::Metal,
            BackendKind::Tpu,
        ] {
            assert_eq!(resolve(k), k);
        }
    }
}

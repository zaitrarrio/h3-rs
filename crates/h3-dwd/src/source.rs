// SPDX-License-Identifier: AGPL-3.0-or-later
//! The adapter's full-weight replacements read through the base model's
//! Diffusers keys.
//!
//! `DWD_Ultraframe.safetensors` (ComfyUI names, the pruned Ref2VA base's
//! layout) carries, besides its LoRA pairs and the DWD head:
//!
//! * every block's `adaln_proj.linear` (weight `[18·d, rank]` + bias) and
//!   the final layer's `norm`, `adaln_proj.linear` and `video_out`, whole
//!   replacements in F16;
//! * blocks 46–49's `attn.out_proj`, `mlp.fc1` and `mlp.fc2` as
//!   `int8_tensorwise` + ConvRot (`.weight` I8, `.weight_scale` F32 `[out,
//!   1]`, `.comfy_quant` JSON), set after dequantization; the base's biases
//!   stay.
//!
//! The node pack applies both as ComfyUI `"set"` patches at strength 1
//! (`adapter_patch.patch_model_with_adapter`); only the LoRA pairs follow the
//! adapter strength.

use crate::convrot;
use h3_core::quant::Stored;
use h3_core::weights::{ComfyPart, SafetensorsDir, WeightSource, comfy_h3_key, comfy_quant_marker};
use h3_core::{Error, Result};

/// The base DiT with the adapter's replacements on top.
pub struct DwdSource<'a> {
    pub base: &'a dyn WeightSource,
    pub adapter: &'a SafetensorsDir,
}

/// What a key of the adapter file is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyKind {
    /// Half of a LoRA pair (`<module>.lora_A.weight` / `lora_B`).
    Lora,
    /// A tensor of the pixel head (`dwd_pixel_refiner.*`, `dwd_norm_out.*`).
    Head,
    /// A replacement of a base tensor.
    Replace,
    /// `weight_scale` / `comfy_quant` of an int8 replacement.
    QuantPart,
}

pub fn key_kind(name: &str) -> KeyKind {
    if name.contains(".lora_A.") || name.contains(".lora_B.") {
        KeyKind::Lora
    } else if name.starts_with("dwd_pixel_refiner.") || name.starts_with("dwd_norm_out.") {
        KeyKind::Head
    } else if name.ends_with(".weight_scale") || name.ends_with(".comfy_quant") {
        KeyKind::QuantPart
    } else {
        KeyKind::Replace
    }
}

impl DwdSource<'_> {
    /// The stored replacement of a Diffusers key, if the adapter has one.
    fn replacement(&self, name: &str) -> Option<(String, ComfyPart)> {
        let (k, part) = comfy_h3_key(name)?;
        (self.adapter.contains_raw(&k) && key_kind(&k) == KeyKind::Replace).then_some((k, part))
    }

    /// A replacement tensor, whole, as f32 (int8 ones dequantized).
    fn load(&self, k: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (dt, shape, data) = self.adapter.raw(k)?;
        if dt != safetensors::Dtype::I8 {
            let v = self.adapter.get(k, &shape)?;
            return Ok((shape, v));
        }
        let base = k.strip_suffix(".weight").ok_or_else(|| {
            Error::Weights(format!("`{k}`: int8 tensor that is not a linear weight"))
        })?;
        if shape.len() != 2 {
            return Err(Error::Weights(format!(
                "`{k}`: int8 weight of shape {shape:?}"
            )));
        }
        let m = comfy_quant_marker(self.adapter, &format!("{base}.comfy_quant"))?;
        if m.get("format").and_then(|v| v.as_str()) != Some("int8_tensorwise") {
            return Err(Error::Weights(format!(
                "`{k}`: comfy_quant format {:?}, expected int8_tensorwise",
                m.get("format")
            )));
        }
        let rotation = (m.get("convrot").and_then(|v| v.as_bool()) == Some(true)).then(|| {
            m.get("convrot_groupsize")
                .and_then(|v| v.as_u64())
                .unwrap_or(256) as usize
        });
        let (rows, cols) = (shape[0], shape[1]);
        let scale = self
            .adapter
            .get(&format!("{base}.weight_scale"), &[rows, 1])?;
        let q: Vec<i8> = data.iter().map(|&b| b as i8).collect();
        Ok((
            shape,
            convrot::dequantize(&q, &scale, rows, cols, rotation)?,
        ))
    }

    /// Every adapter key that is neither a LoRA pair nor the head nor a
    /// replacement of a tensor the base holds: an adapter for another model.
    pub fn unknown_keys(&self) -> Vec<String> {
        self.adapter
            .names()
            .filter(|n| match key_kind(n) {
                KeyKind::Replace => !self.replaces_base(n),
                KeyKind::QuantPart => {
                    let base = n.rsplit_once('.').map_or("", |(b, _)| b);
                    !self.adapter.contains_raw(&format!("{base}.weight"))
                }
                _ => false,
            })
            .map(str::to_string)
            .collect()
    }

    /// Whether the ComfyUI key `k` names a tensor the base model holds (a
    /// Diffusers key maps onto it).
    fn replaces_base(&self, k: &str) -> bool {
        diffusers_keys(k)
            .iter()
            .any(|d| comfy_h3_key(d).is_some_and(|(c, _)| c == k) && self.base.contains(d))
    }
}

/// The Diffusers keys that read the ComfyUI key `k` (the inverse of
/// [`comfy_h3_key`] for the tensors DWD replaces).
fn diffusers_keys(k: &str) -> Vec<String> {
    let fixed = [
        ("final_layer.video_out.", "proj_out."),
        ("final_layer.audio_out.", "audio_proj_out."),
        ("final_layer.adaln_proj.linear.", "norm_out.linear."),
        ("final_layer.norm.", "norm_out.norm."),
    ];
    for (c, d) in fixed {
        if let Some(rest) = k.strip_prefix(c) {
            return vec![format!("{d}{rest}")];
        }
    }
    let Some(rest) = k.strip_prefix("blocks.") else {
        return vec![k.to_string()];
    };
    let Some((n, field)) = rest.split_once('.') else {
        return vec![];
    };
    let p = format!("transformer_blocks.{n}.");
    match field {
        "attn.out_proj.weight" => vec![format!("{p}attn.to_out.0.weight")],
        "mlp.fc1.weight" => vec![format!("{p}ff.net.0.proj.weight")],
        "mlp.fc2.weight" => vec![format!("{p}ff.net.2.weight")],
        "attn.qkv_proj.weight" => ["to_q", "to_k", "to_v"]
            .iter()
            .map(|x| format!("{p}attn.{x}.weight"))
            .collect(),
        other => vec![format!("{p}{other}")],
    }
}

fn part_rows(v: &[f32], rows: usize, part: ComfyPart) -> Vec<f32> {
    let per = v.len() / rows;
    match part {
        ComfyPart::Whole => v.to_vec(),
        ComfyPart::Third(i) => {
            let n = rows / 3;
            v[i * n * per..(i + 1) * n * per].to_vec()
        }
        ComfyPart::SwapHalves => {
            let h = rows / 2;
            [&v[h * per..], &v[..h * per]].concat()
        }
    }
}

fn squeeze(s: &[usize]) -> Vec<usize> {
    s.iter().copied().filter(|&d| d != 1).collect()
}

impl WeightSource for DwdSource<'_> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let Some((k, part)) = self.replacement(name) else {
            return self.base.get(name, shape);
        };
        let (full, v) = self.load(&k)?;
        let mut got = full.clone();
        if let ComfyPart::Third(_) = part {
            got[0] /= 3;
        }
        if squeeze(&got) != squeeze(shape) {
            return Err(Error::Weights(format!(
                "adapter `{k}` is {full:?}, `{name}` wants {shape:?}"
            )));
        }
        Ok(part_rows(&v, full[0], part))
    }

    fn contains(&self, name: &str) -> bool {
        self.replacement(name).is_some() || self.base.contains(name)
    }

    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        match self.replacement(name) {
            Some((k, part)) => {
                let mut s = self.adapter.raw(&k)?.1;
                if let ComfyPart::Third(_) = part {
                    s[0] /= 3;
                }
                Ok(s)
            }
            None => self.base.shape(name),
        }
    }

    fn stored(&self, key: &str) -> Result<Option<Stored>> {
        if self.replacement(&format!("{key}.weight")).is_some() {
            return Ok(None);
        }
        self.base.stored(key)
    }

    fn has_linear(&self, key: &str) -> bool {
        self.replacement(&format!("{key}.weight")).is_some() || self.base.has_linear(key)
    }
}

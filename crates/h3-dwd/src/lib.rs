// SPDX-License-Identifier: AGPL-3.0-or-later
//! DWD UltraFrame (`Relic-Studios/DWD-UltraFrame`, Hansheng Chen /
//! LakonLab's pi-H3 DWD adapter and Relic Studios' ComfyUI node pack) for
//! h3-rs.
//!
//! This crate is licensed AGPL-3.0-or-later, as the node pack and the
//! adapter weights it follows are: it is kept apart from the rest of h3-rs,
//! and the `h3` binary includes it only when built with the `dwd` feature.
//!
//! * [`source`]: the adapter's full-weight replacements (AdaLN, final layer,
//!   INT8 ConvRot blocks 46–49) over a ComfyUI single-file base;
//! * [`convrot`]: INT8 ConvRot dequantization;
//! * [`head`]: the DWD pixel head (norm, feature expansion, Sol-H3 layers,
//!   pixel projections);
//! * [`sampler`]: the pi-Flow modes;
//! * [`pipeline`]: the two-stage run with the latent upscaler.
//!
//! The adapter's LoRA pairs load through [`h3_core::lora::Adapter::open_comfy`].

pub mod check;
pub mod convrot;
pub mod head;
pub mod pipeline;
pub mod sampler;
pub mod source;

pub use head::DwdHead;
pub use pipeline::{Clip, Job, UltraFrame};
pub use sampler::Mode;
pub use source::DwdSource;

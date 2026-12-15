# h3-dwd: DWD UltraFrame for h3-rs (AGPL-3.0-or-later)

[`Relic-Studios/DWD-UltraFrame`](https://huggingface.co/Relic-Studios/DWD-UltraFrame)
on h3-rs's backends: LakonLab's pi-H3 DWD adapter (`DWD_Ultraframe.safetensors`)
over ComfyUI's single-file MiniMax-H3 Ref2VA base, the pi-Flow two-stage
sampler with the LMS latent upscaler, and the DWD pixel head (a Sol-H3
refiner that turns the DiT's last hidden rows straight into pixels: no video
VAE decode).

**Licence.** The node pack (`comfyui-dwd-ultraframe`, derived from
ComfyUI-piFlow) and the adapter weights are AGPL-3.0-or-later, so this crate
is too (`LICENSE`). The rest of h3-rs does not depend on it; the `h3` binary
includes it only when built with `--features dwd`, and such a binary is
covered by the AGPL.

## What is here

| module | what | held to |
| --- | --- | --- |
| `source` | overlay `WeightSource`: the adapter's whole replacements (`adaln_proj` of every block, `final_layer`), blocks 46–49's INT8 ConvRot linears dequantized, everything else from the base; an unknown adapter key is an error | `tests/source.rs` |
| `convrot` | `int8_tensorwise` + ConvRot (`W = q·s·H`, H the normalised 256-point Hadamard) | comfy_kitchen, 1e-5 (`tests/parity.rs`) |
| `head` | `dwd_norm_out`, the feature expansion onto the Sol grid, the refiner (`h3_model::fast_vae::FastDecoder::forward_rows`, global rows = registers + one per 5-latent block), first-frame / later-frame projections, colour denormalisation | the pack's `SolH3DWDHead` on a tiny config, < 2e-5 |
| `sampler` | pi-Flow modes `fast` / `cinema` / `draft`, video shift 12, audio 6 | the pack's `_compute_piflow_sigmas`, 1e-6 |
| `pipeline` | stage 1 at the low canvas, latent ×2 upscale, renoise (seed + 1), stage 2, the head at stage 2's last step | `tests/pipeline.rs` (tiny, CPU) |
| `check` | the head on any backend against the CPU | `h3 ultraframe-check --backend B` |

The adapter's rank-64 LoRA pairs (blocks 0–45, `attn.out_proj`, `mlp.fc1`,
`mlp.fc2`, Comfy names) load through `h3_core::lora::Adapter::open_comfy` and
run as an unmerged branch like every h3 LoRA.

Fixtures: `reference/make_fixtures.py` (torch 2.15.0+cpu, the node pack at
f3eab37, ComfyUI and comfy_kitchen on the CPU) writes
`tests/fixtures/dwd_tiny.safetensors` and `dwd_sigmas.json`.

## Running

```bash
cargo build --release -p h3-cli --features dwd
h3 ultraframe --base minimax_h3_ref2va_bf16.safetensors \
  --adapter DWD_Ultraframe.safetensors --upscaler h3_upscaler_lms_v0.1.safetensors \
  --model-dir h3-base --prompt "..." --mode fast --out clip.y4m
```

`--model-dir` supplies the text encoder, tokenizer and audio VAE. No video
VAE is read.

## Status

- Checked: the CPU (ground truth) and WebGPU on lavapipe, the head's
  `ultraframe-check` at 2.8e-4. It uses only existing backend ops, so CUDA,
  Metal and TPU run it through kernels `h3 check` already holds, but
  `ultraframe-check` has not run on those yet.
- Not yet run on the real weights, on a GPU, or against the pack end to end
  at full size. No speed claim.
- Not ported: the pack's sparse-attention preset (dense attention is used)
  and its Ref2VA reference inputs (text-only T2VA through the Ref2VA DiT).

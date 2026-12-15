# 2026-12-15 · RunPod RTX PRO 6000 Server Edition · DWD UltraFrame on real weights

First run of `h3 ultraframe` (`crates/h3-dwd`, `--features dwd`) on real
weights and a GPU, beside fastvideo-rs's port of the same recipe.

## Hardware

- RunPod pod, 1 × RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB),
  driver 595.112.07, 600 W power limit; no network volume (weights fetched
  from R2 onto the container disk).

## Weights (R2 `fv-weights/weights/`, each with `sha256.txt`)

- `dwd-ultraframe/d4f51936b78ff73c3509d5bde561562fc192fa4a/DWD_Ultraframe.safetensors`
  (2,736,748,824 B; `Relic-Studios/DWD-UltraFrame`; 8 Sol refiner layers,
  all F16).
- `h3-latent-upscaler/5a2770de134c2f006790dddcb9ecaad3d88836f2/latent_upscaler/h3_upscaler_lms_v0.1.safetensors`
  (690,593,048 B).
- `minimax-h3-comfy/4b53a35191437de05370da548e59aeabe2a5a09a/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors`
  (40,225,724,176 B).
- `h3-base` for the text encoder, tokenizer and audio VAE.

## Checks

- `h3 check --backend cuda`: 263 / 263 (tolerance 3e-2).
- `h3 ultraframe-check --backend cuda`: 3 / 3 (4.69–4.79e-3, tolerance 3e-2).

## Clips

Prompt "A red fox trots through fresh snow in a sunlit pine forest, breath
steaming in the cold air, cinematic tracking shot.", `--mode fast`, seed
1007, 124 frames, bf16 weights, dense attention.

| canvas | load | stage 1 | upscale | stage 2 + head | total after load | peak VRAM |
|---|---|---|---|---|---|---|
| `--low 480x832 --high 960x1664` | 117.9 s | 2 × 2.74 s | 2.0 s | 24.5 s | 32.3 s | 60.0 GB |
| default (2K) | 119.2 s | 2 × 10.7 s | 4.6 s | 102.4 s | 129.2 s | 83.5 GB |

Both clips are clean, with audio: the fox in the snowy forest, no seams or
texture. The head runs from the last step's hook and its download is the
first sync after stage 2's queued kernels, so `head` in the log (24.5 /
102.4 s) is stage 2's device time too: the two are not separable here. Not compared with the ComfyUI node pack end to end.

## Cross-check with fastvideo-rs

`H3_DWD_DUMP=DIR` on the 960 run wrote the head's input rows, its stages
(normed, expanded, refined) and its pixels. fastvideo-rs's `ultraframe check
--dump DIR` ran its own head on those rows: pixels 1.6e-3 relative, every
stage ≤ 3.8e-3. This found a bug on the fastvideo-rs side, not here: it
counted 0 refiner layers in a lazily opened adapter, and its clips carried a
grid texture until that was fixed.

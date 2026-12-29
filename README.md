# h3-rs

MiniMax H3 (video + 32 kHz stereo audio) on desktop GPUs, in Rust, following
the approach of [fastwan-rs](https://github.com/zaitrarrio/fastwan-rs): one
small fused op vocabulary (`h3_core::Backend`), a CPU reference that defines
every op, WebGPU and CUDA backends checked against it, and the conditioning
and modulation precomputed so the 33 B model fits a consumer card.

Every recipe of the [FastVideo MiniMax H3 cookbook](https://haoailab.com/FastVideo/cookbook/minimax-h3/)
is a `--variant`:

| `--variant` | checkpoint | forwards | attention |
|---|---|---|---|
| `h3` | `MiniMaxAI/MiniMax-H3` (T2VA, FL2VA, Ref2VA) | 49 | dense |
| `h3-plug4` | the base plus `Efficient-Large-Model/LongLive-Plug-MiniMax-H3-few-step` (LoRA; T2VA, FL2VA and Ref2VA by transfer) | 4 | dense |
| `fasth3-v1` | `FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree` | 4 | VSA 0.9 |
| `fasth3-v2` | `FastVideo/FastVideo-FastH3-8-Step-V2` | 8 | VSA 0.8 |
| `fasth3-trim` | `FastVideo/FastVideo-FastH3-Trim-8-Step` (42 blocks; bf16 HF tree or the ComfyUI single-file NVFP4) | 8 | VSA 0.8 |
| `fasth3-omni` | `FastVideo/FastVideo-FastH3-Omni-8-Step-V1` (Ref2VA, PDD) | 8 | VSA 0.9, tile 128 |
| `pika-flex` | `Pika-Labs/Pika-H3-Flex` (FL2VA / Ref2VA LoRA, 480p / 768p) | 6 | dense |
| `pika-plug4` | Pika Flex plus LongLive-Plug's few-step LoRA (the release's transfer; `--variant-dir` holds Pika's `fl2va/`, `ref2va/` and `generator_lora.safetensors`) | 4 | dense |
| `regen-2k` | `Efficient-Large-Model/Open-H3-Regenerate-2K` (`h3 regen2k`) | 3 | dense / VSA |

Run with the released weights on an RTX PRO 6000 Server Edition
(`docs/runs/2026-11-08-vast-pro6000-server-variants`): `h3` T2VA / FL2VA /
Ref2VA, `fasth3-omni` Ref2VA, and `fasth3-v2` / `fasth3-trim` (earlier
records). `pika-flex` FL2VA / Ref2VA and `regen-2k` ran on RunPod's Server Edition
after two fixes (renoise noise rows, the Regen decoder choice;
`docs/runs/2026-11-12-runpod-pro6000-variants`). Every variant of the
table has produced a coherent clip from the released weights. The RunPod
volume now holds every variant's weights (V2, Omni and the Trim NVFP4 file
added 2026-11-12, plus a stored MXFP8 V2 and the AdaLN tables), and the
fastest recipe reproduces from it: V2 denoise 37.9 s, decode 5.8 s,
44.3 s after load on a Server Edition (36.6 / 5.7 / 42.9 s with FP8 P·V,
`docs/runs/2026-11-14-runpod-6000s-probe-bug`); Omni Ref2VA 8 × 14.2 s and Trim
NVFP4 8 × 5.5 s there (`docs/runs/2026-11-12-runpod-pro6000-v2-omni-trim`).

On a 32 GB RTX 5090 (RunPod, 600 W) against ComfyUI's H3 template as the
[h3-speedups page](https://plox-1.github.io/h3-speedups/) times it on the
same card class, prompt, canvas and seed
(`docs/runs/2026-11-13-runpod-5090-vs-comfy`; weights streamed, the
resident recipe needs more than 32 GB):

| 1344×768, seed 1 | ComfyUI total / sampler | h3-rs denoise + decode / denoise |
|---|---|---|
| FastH3-V2, 8 steps, 124 frames | 54.1 s / 45.2 s | **48.9 s / 42.6 s** (`--pv8`; 45.5 / 39.2 s with every block MXFP8) |
| FastH3 v1, 4 steps, 124 frames | 33.3 s / 23.9 s | 30.1 s / 24.0 s |
| FastH3-V2, 362 frames (15 s) | 213.6 s / 185.6 s | 208.9 s / 190.8 s |
| raw H3, 25 euler steps, dense | 181.7 s / 169.0 s | **199.4 s / 193.0 s** (`--qk8 --pv8`; 189.9 / 183.5 s with every block MXFP8; 328 s bf16 attention) |
| raw H3, 25 steps, block-sparse keep 10 %, 5 dense first steps | 131.4 s / 122.7 s | **130.9 s / 123.9 s** (`--attention vsa --vsa-sparsity 0.9 --dense-first-steps 5 --pv8`) |
| raw H3, 25 steps, block-sparse keep 10 %, 3 dense first steps | 118.0 s / 109.6 s | 124.0 s / 116.8 s |

Both rows run INT8 Q·Kᵀ + FP8 P·V attention (`--qk8 --pv8`,
SageAttention2's recipe) against ComfyUI's Kitchen int8, with the
blocks streamed from page-locked host memory and the MXFP8 GEMMs
row-split where the card prefers it; the V2 recipe is ahead of
ComfyUI's row on both of the page's numbers, the dense base 1.13×
behind on the step (the attention call is 82 ms, what ComfyUI's step
implies; the rest is the GEMM side and the recipe's five bf16 edge
blocks). Measured on a 600 W RTX 5090 of the faster kind, clips byte
for byte the released binary's (`docs/runs/2026-11-13-vast-5090-streaming-gemm`);
the slower pod kind is ~8 % behind on everything.

The MLX recipes of the cookbook use the same checkpoints; on Apple GPUs the
WebGPU backend runs them through Metal.

| backend | runs on | precision | status |
|---|---|---|---|
| `cpu` | anywhere | f32 | the reference every backend is checked against (`cargo test --workspace`) |
| `wgpu` | NVIDIA, AMD, Intel, Apple (Vulkan / DX12 / Metal) | f32 activations, f16 weights (int8 / int4 weight-only) | 90 / 90 checks on an RTX A6000 (NVIDIA Vulkan) and on lavapipe in CI; runs the full 1344×768×124 geometry at 7.6 s per block on the A6000, 16× slower than CUDA |
| `cuda` | NVIDIA sm_80+ | bf16, cuBLASLt GEMMs, tensor-core attention and VSA | 90 / 90 checks on an RTX A6000; real clips from FastH3-V2 and FastH3-Trim |
| `metal` | Apple Silicon (macOS only, `--features metal`) | f32 activations, f16 weights (int8 / int4 weight-only, in-kernel dequant) | implemented, Linux + darwin-target checks clean; `h3 check --backend metal` 205 / 205 on a virtual Mac (paravirtual GPU) and one real-weights clip there; not yet on Apple Silicon hardware, explicit-only — see `docs/metal.md` / `docs/nomac-test.md` |
| `tpu` | Google TPU (`--features tpu`, PJRT plugin `libtpu.so`) | bf16 activations and weights on a TPU (f32 selectable); quantized formats dequantized at load | StableHLO lowering of every op, 205 / 205 checks on XLA's CPU client standing in for the device; **not yet run on a TPU**, explicit-only, VSA as masked dense attention, the 8-bit recipes on the host reference — see `docs/tpu.md` |

Measured on a vast.ai **RTX A6000** (48 GB, 300 W, driver 570.195.03),
1344×768×124 (5.2 s), VSA 0.8, int8 weights, precomputed AdaLN tables
(`docs/runs/2026-11-06-vast-a6000-first-gpu`):

| | FastH3-V2, A6000, int8 | FastH3-V2, **RTX PRO 6000 Max-Q**, bf16 | FastH3-Trim NVFP4 (ComfyUI file), PRO 6000 | FastH3 4-step V1, PRO 6000, int8 |
|---|---|---|---|---|
| denoise | 201 s (25.1 s / forward) | 79.5 s (9.6–10.1 s / forward) | 67.8 s (8.2–8.6 s) | 35.0 s (4 forwards) |
| decode | 44 s | **11.9 s** (was 20.5) | 17.4 s | 20.4 s |
| audio decode | | **0.24 s** (was 0.46) | 0.46 s | 0.46 s |
| peak device memory | | 56.2 GB | 24.4 GB | 37.0 GB |

(`docs/runs/2026-11-07-vast-pro6000-clips`, decode and audio from
`…-pro6000-decode`; the Max-Q is the 300 W card and runs the denoise
power-capped at ~1.4 GHz, not its 3.09 GHz boost.)

On the **RTX PRO 6000 Server Edition (600 W)**, fastvideo-rs's gold GPU
(`docs/runs/2026-11-07-vast-pro6000-server-mxfp8`), the same V2 clip:

| | h3-rs bf16 | h3-rs stored `mxfp8` + `--decoder-weights mxfp8` | + `--vsa-qk8` | + `--pv8` (2026-11-14, RunPod's Server Edition) | fastvideo-rs (MXFP8) |
|---|---|---|---|---|---|
| denoise | 50.0 s | **38.9 s** | **37.2 s** | **36.6 s** (37.1 s streamed) | 45.8 s |
| video decode | 8.2 s | **5.6 s** (51 dB against the bf16 decode) | 5.8 s | 5.7 s | 4.7 s MXFP8 / 6.3 s bf16 |
| total after load | 58.7 s | **45.0 s** | **43.6 s** | **42.9 s** | |
| load | 76 s | **37 s** (25.6 GB checkpoint) | 84 s (quantized at load) | 31 s (stored, staged) | |
| peak device memory | 56.2 GB | **37.9 GB** | | 39.6 GB (18.7 GB streamed) | 61.0 GiB |

`--vsa-qk8` runs the VSA fine stage's Q·Kᵀ in INT8 (SageAttention's
recipe; `docs/runs/2026-11-08-vast-pro6000-server-variants`): the fine
stage goes 35.4 → 30.6 ms per call including its helpers, the clip keeps
the scene (17.5 dB against bf16 attention, the same band as MXFP8 against
bf16 weights). `--pv8` adds FP8 P·V (SageAttention2's second half: E4M3
V and P, the row maximum rounded up to an integer so the CPU oracle
reproduces the kernel's rounding): on an RTX 5090 the fine stage goes
34.2 → 27.6 ms per call and the V2 denoise 51.5 → 49.2 s, the dense base
attention call 112–120 → 82 ms and its step 9.5–10.4 → 7.8–8.7 s, at the
same ~22 dB band against the INT8-only clips
(`docs/runs/2026-11-13-runpod-5090-fp8-pv`). Unmeasured on the Server
Edition.

`--weights mxfp8` runs blocks 2–46 as W8A8 on the FP8 tensor cores
(cuBLASLt `VEC32_UE8M0`, sm_100+; emulated in bf16 elsewhere); the clip
keeps the scene (17 dB PSNR against bf16, as int8's 18.5 dB: the DMD
sampler turns weight rounding into texture). `h3 quantize --weights mxfp8
--skip-adaln` stores it once (65 GiB → 25.6 GB in 117 s, loads in 104 s
instead of 202 s). `--decoder-weights mxfp8` does the same for the video
decoder's block linears and is visually the bf16 decode
(`docs/runs/2026-11-08-vast-pro6000-ws-mxfp8-stored`,
`…-server-best`).

Per block at that geometry: 470 ms VSA / 815 ms dense on the A6000, 230 /
354 ms on the L40S. The VSA phases on the L40S after the kernel work in
`docs/runs/2026-11-07-vast-l40s-vsa-phases`: fine stage 66.5 ms (was 87),
coarse + top-k 3.6 ms (was 6.4), pool 2.8 ms; the fine stage is still
~2.7× its tensor-core floor and the record says what to try next.
Parity with PyTorch at the tiny scale: the fixtures from
`scripts/reference/make_fixtures.py` (FastVideo b4faeae, transformers 5.23.0,
2026-11-14) hold the DiT, both VAEs and the Qwen3-VL conditioner within 2e-3
of the reference (`cargo test -p h3-model --test parity`, `-p h3-text --test
parity`); the clips themselves match their prompts
(`docs/runs/2026-11-06-vast-a6000-first-gpu/*.png`).

## Install

Prebuilt Linux x86_64 binaries are attached to every [GitHub release](https://github.com/zaitrarrio/h3-rs/releases),
with release notes and a `.sha256` per file. Pick the CUDA generation your driver supports
(12.8 needs R570+); the CUDA libraries are loaded at run time, and the WebGPU and CPU backends
are in the same binary.

```bash
tar -xzf h3-<version>-x86_64-linux-cuda12.tar.gz
./h3-<version>-x86_64-linux-cuda12/h3 --version
```

Versions come from Conventional Commit PR titles (`feat:`, `fix:`, `perf:`, `!` for breaking) through
semantic-release; `docs/` and `chore:` changes release nothing.

## Use

```bash
cargo build --release                      # WebGPU + CPU
cargo build --release --features cuda      # + CUDA (no CUDA toolkit needed to build)
```

```bash
./target/release/h3 check --backend wgpu          # every kernel and tiny model vs the CPU reference
./target/release/h3 plan --variant fasth3-v2 --weights int4-hqq-g64 --vram-gib 24
./target/release/h3 bench --variant fasth3-v2 --layers 4 --steps 2   # synthetic weights, real geometry
```

### Download

```bash
h3 download --variant fasth3-v2 --dry-run   # list the files and sizes first
h3 download --variant fasth3-v2             # base tree into ./h3, V2 into ./fasth3-v2
h3 download --variant h3-plug4 --variant-dir plug4
```

`h3 download` fetches a variant's weights from Hugging Face, where every
tree in the table above lives publicly — no account, no credentials.
`HF_TOKEN` is the documented credential path for gated repos and rate
limits: set it in the environment (never as an argument or in a log
line) and the command sends it as a Bearer header. The transfer itself
runs through `weights`, the shared ranged-transfer library
(`weights-rs`): parallel ranged GETs with
`DEST.part` + `DEST.part.done` resume, so an interrupted download
finishes where it stopped. It downloads only what a run loads: the base tree's `transformer/` (when the
variant has none of its own), `vae/`, `audio_vae/`, `text_encoder/`,
`tokenizer/` and `processor/`, plus the variant's own `transformer/` (or
`transformer_ref/`), adapters and `fastvideo_inference.json`. A variant
repository's own copies of the text encoder are never fetched — the base
tree's is used; its `vae/` is fetched only for the releases whose video
VAE is their own (the Trim family and `fasth3-qad-v2`, read from
`--variant-dir/vae`). Every file is verified (size, and sha256 from
the repo's LFS record), a partial file resumes with HTTP Range, and the
free-space pre-check fails fast with the required vs available bytes
before anything is downloaded. Re-running the command skips verified
files, so an interrupted download finishes where it stopped. `--only
PATH` (repeatable) restricts the plan to one file or directory, and
`--dry-run` lists the plan without downloading.

Sizes (Hugging Face, December 2026; the base tree's text encoder is
64 GiB of it — the base tree is ~144 GB without `transformer_ref/`,
~210 GB with it):

| `--variant` | into `--model-dir` | into `--variant-dir` | total |
|---|---|---|---|
| `h3` | 210 GB (incl. `transformer_ref/`; `--no-ref`: 144 GB) | — (same tree) | 210 GB |
| `h3-plug4` | 210 GB | 2.8 GB (`generator_lora.pt`, see below) | 213 GB |
| `h3-turbo4` / `-ref` / `turbo8` / `-ref` | 144 GB | 1.4–1.5 GB (the LoRA) | 146 GB |
| `h3-cfg` | 144 GB | 2.8 GB | 147 GB |
| `fasth3-v1` / `fasth3-v2` | 78 GB | 70 GB | 148 GB |
| `fasth3-trim` | 78 GB | 12 GB | 90 GB |
| `fasth3-omni` | 78 GB | 70 GB (`transformer_ref/`) | 148 GB |
| `pika-flex` | 78 GB | 138 GB (both DiTs + both task LoRAs) | 216 GB |
| `pika-plug4` | 78 GB | 141 GB (Pika's trees + the plug pickle) | 219 GB |
| `longlive-h3` | 144 GB (incl. `transformer_ref/`) | 66 GB | 210 GB |
| `regen-2k` | 78 GB | 87 GB (`base_model/transformer`, `lora/`, `vae_fast/`, `latent_upsampler/`) | 165 GB |

The newer quantized releases (`fasth3-trim-bf16`, `fasth3-trim-fp8`,
`fasth3-qad-v2`, `fasth3-omni-fp8`, `fasth3-omni-nvfp4`) download the
same way; `--dry-run` lists their exact sizes from the repository
listing.

No prompt-embeddings download is needed: prompts are encoded live by
the base tree's Qwen3-VL text encoder, or precomputed once with
`h3 encode` into a gallery (`generate --embeds`, `serve --gallery`).

The private R2 mirror (`fv-weights`, no public URL) cannot be read by a
binary holding no Cloudflare credentials, so R2 goes through a fetch
plan: `scripts/runpod/fetch_plan.py` mints 6-hour presigned URLs with the
operator's credentials, and `h3 download --plan plan.txt [--dest-root
DIR]` downloads those lines. A plan's files verify by size only (the plan
carries no sha256) and its URLs go stale when they expire — re-mint the
plan; already-downloaded files are skipped.

Two weights need a step after the download: LongLive-Plug ships as a
torch pickle (`generator_lora.pt`), converted with
`python3 scripts/reference/convert_longlive_plug.py <variant-dir>`
before `generate` reads it; and `regen-2k` also needs `adaln_t_table.bin`
(1025×8 f32), which is not a file of any Hugging Face repo — fetch it
separately, as the Regenerate-at-2K section says. `--tae` also fetches
the TAEH3 preview decoder (`madebyollin/taehv`), whose repo is gated and
needs `HF_TOKEN`.

The manual equivalent is still `huggingface-cli`:

```bash
huggingface-cli download MiniMaxAI/MiniMax-H3 \
    --include "vae/*" "audio_vae/*" "text_encoder/*" "tokenizer/*" "transformer/*" --local-dir h3
huggingface-cli download FastVideo/FastVideo-FastH3-8-Step-V2 --local-dir fasth3-v2
```

### Fit the card

```bash
# AdaLN tables for the variant's timestep ladder: the 13 B modulation weights
# are then never read again (174 MB for the 8-step ladders).
h3 adaln-tables --variant fasth3-v2 --model-dir h3 --variant-dir fasth3-v2 --out v2.tables
# Check a table file against a preset without reading any weights:
h3 adaln-tables --variant fasth3-v2 --model-dir h3 --variant-dir fasth3-v2 --out v2.tables --check
# A 4-bit DiT without the AdaLN weights: ~12 GB instead of 66 GB.
h3 quantize --variant fasth3-v2 --model-dir h3 --variant-dir fasth3-v2 \
    --weights int4-hqq-g64 --skip-adaln --out fasth3-v2-int4.safetensors
```

Tables are F16 unless `--f32`; an F16 table makes another sample of the
scene than the run computing its own; `--f32` keeps the computed rows
(it reproduced h3-plug4's run bit for bit, not every preset's).
Every preset's tables are precomputed in R2 `fv-weights` under
`weights/h3-rs/tables/` (`docs/runs/2026-12-14-runpod-pro6000-adaln-tables`).

ComfyUI single-file checkpoints (`fastvideo_fasth3_trim_8step_nvfp4.safetensors`
and the like) are read directly: `--transformer <file>`; their NVFP4 linears
stay packed on device. By default a stored activation scale selects W4A4.
Without that scale the CUDA path expands the weights into scratch space
for BF16 computation. For performance experiments, start the server with
`H3_NVFP4_A4=1` to force 4-bit activations or `H3_NVFP4_A4=0` to keep
16-bit activations. This choice can change the generated video and audio.
`/api/info` reports the requested policy in `settings.nvfp4_activation_policy`
and each job reports stage timings in seconds at `/api/jobs/<id>`.

`--weights int8 | int4[-hqq][-gN][-ffn] | nvfp4` quantizes at load as well;
`--stream-blocks` keeps the block weights in host memory and uploads them per
step; `h3 plan` tells what fits. On a 24 GB RTX 4090 (450 W) FastH3-V2 at
1344×768×124 streams in 19.1 GB: denoise 107 s, 125.7 s with decode, with
bf16 weights and `--vsa-qk8 --pv8` (`docs/runs/2026-11-14-vast-4090-24gb`).

### One clip

```bash
h3 generate --variant fasth3-v2 --model-dir h3 --variant-dir fasth3-v2 \
    --transformer fasth3-v2-int4.safetensors --tables v2.tables \
    --prompt "A red fox trots through fresh snow at dawn; snow crunches under its paws." \
    --width 1344 --height 768 --frames 124 --seed 7 --out fox.y4m
ffmpeg -i fox.y4m -i fox.wav -c:v libx264 -pix_fmt yuv420p -c:a aac fox.mp4
```

Keyframes: `--first-image a.png --last-image b.png` (FL2VA; `--variant pika-flex`
for Pika). References: `--task ref2va --ref image:a.png --ref video:clip.y4m,audio=clip.wav
--ref audio:song.wav` in presentation order; `--continue tail.y4m` for a
continuation clip. Omni: `--variant fasth3-omni`. LongLive-Plug's
four-step adapter ships as a torch pickle; convert it once and point
`--variant-dir` at its download:

```bash
huggingface-cli download Efficient-Large-Model/LongLive-Plug-MiniMax-H3-few-step --local-dir plug4
python scripts/reference/convert_longlive_plug.py plug4      # writes plug4/generator_lora.safetensors
h3 generate --variant h3-plug4 --model-dir h3 --variant-dir plug4 --prompt "…" --out clip.y4m
```

On the 600 W Server Edition with `--weights mxfp8 --decoder-weights mxfp8
--pv8` it makes a photographic 1344×768×124 clip in 34.7 s after load
(denoise 28.4 s), the fastest clip h3-rs makes on that card (FastH3-V2's
best: 43.3 s), and FL2VA / Ref2VA work through the same adapter. Its LoRA
runs as an unmerged branch: merged, its delta (2·10⁻⁴ of the weights)
rounds away in bf16 and MXFP8 and the clips change
(`docs/runs/2026-11-15-runpod-6000s-longlive-plug`).

The prompt is encoded by the native Qwen3-VL port on the chosen backend.
`--encoder auto | stream | host | resident` places its 50 language layers:
read from the checkpoint per prompt, a page-locked RAM copy, or on the
device. `auto` picks resident when the device's free memory (measured after
everything else is loaded) holds them plus 16 GB, else host, else stream,
and stream for one-prompt runs. `--encoder-weights int8` halves them
(`h3 quantize-encoder` stores a tree that opens in 7 s). `--prompt-cache DIR`
reuses encoded prompts across runs. `h3 encode` stores prompts in a gallery,
so `--embeds` and `serve --gallery` work without the encoder; `serve
--gallery` with `--encoder` serves the gallery first, then the cache, then the
live encoder. On a Server Edition: bf16 resident 35 s to open and ~0.1 s per
prompt, int8 resident 7 s / 0.1–0.2 s, bf16 streamed 6.5 s per prompt
(`docs/runs/2026-11-18-runpod-text-encoder`).

### Draft tier

A fast LongLive-Plug draft (4 forwards), then a 2K refinement of the one you keep:

```bash
h3 adaln-tables --variant draft --variant-dir plug4 --model-dir h3 --out draft.tables
h3 generate --variant draft --variant-dir plug4 --model-dir h3 --tables draft.tables \
    --tier 480p --weights mxfp8 --decoder-weights mxfp8 --pv8 --preview --tae taeh3.safetensors \
    --prompt "..." --out draft.y4m
h3 regen2k --regen-dir regen --model-dir h3 --draft draft.y4m --prompt "..." \
    --adaln-table adaln_t_table.bin --out final-2k.y4m
```

`--tier 288p` (480×288, H3's smallest canvas on its 32-pixel grid), `480p`
(832×480) or `768p` (1344×768) works for every variant, at any `--aspect`;
a `--width` / `--height` off the grid (480×272) renders the next canvas up
and is centre-cropped.
`--upscale realesr-animevideov3.safetensors` (Real-ESRGAN ×4, fastwan-rs's
network, `https://weights.fastwan.dev/v1/realesr-animevideov3.safetensors`)
upscales the finished frames at any size, `--upscale-factor 2 | 3` resampling
the ×4 output; `h3 regen2k` takes a draft of any aspect (a 9:16 draft becomes
1440×2560). On a
600 W RTX PRO 6000 Server Edition a 480p draft takes 8.6 s after load and
Regen-2K 446 s; the 2K clip keeps the draft's composition
(`docs/runs/2026-11-17-vast-pro6000-turbo-cfg-draft`). A 480×288 draft takes
4.0 s and its ×4 upscale 1.7 s (measured as the old 272p tier, the same
canvas cropped to 480×272), but 288p is below H3's trained tiers and can
ghost; a Ref2VA draft (`--task ref2va --ref
image:a.png`, tables from `h3 adaln-tables --task ref2va`) takes 19.4 s of
denoise at 480p (`docs/runs/2026-11-17-vast-pro6000-ref2va-upscale`).

### Regenerate at 2K

```bash
huggingface-cli download Efficient-Large-Model/Open-H3-Regenerate-2K --local-dir regen
# adaln_t_table.bin is not redistributed: it is the `adaln_t_table` tensor of
# Comfy-Org/MiniMax-H3 (1025×8 f32); fetch it and pass the raw bytes.
h3 regen2k --regen-dir regen --model-dir h3 --draft fox.y4m --prompt "..." \
    --adaln-table adaln_t_table.bin --out fox-2k.y4m
```

The 2K latents are decoded by the base model's VAE, as in FastVideo's
pipeline. `--fast-vae <tree>/vae_fast` decodes them with the release's
Sol-H3 decoder instead (windowed attention, one pass over the whole clip);
`h3 vae-roundtrip --model-dir <h3-base> --input clip.y4m --fast-vae …`
compares the two decoders on the same latents.

### Prompt-to-clip demo

```bash
h3 serve --variant fasth3-v2 --model-dir h3 --variant-dir fasth3-v2 --tables v2.tables \
    --weights int4-hqq-g64      # then open http://127.0.0.1:7860/
```

`h3 serve` keeps the DiT and the decoders resident, encodes prompts with the
conditioner (or a `--gallery`), and serves `web/demo.html`: prompt, size,
length, seed; the steps and the decode land as they finish, frames play as
they arrive and the soundtrack plays with them. `--synthetic` runs a tiny
random model for trying the page without weights. The engine listens on
127.0.0.1 and answers CORS for one `--allow-origin` only.

`--upscale realesr-animevideov3.safetensors` adds an "Upscale after
decoding" box: the clip plays at its own size as soon as it decodes, then
Real-ESRGAN runs on the engine and the page switches to the upscaled frames
(×4 for 480×288 → 1920×1152, ×3 for 480p → 2496×1440, ×2 above; a button
flips back to the original size). The size menu also offers 480×288 and
288×480 (288p); a request off the 32-pixel grid (480×272) renders the next
canvas up and is centre-cropped.

## Container

`ghcr.io/zaitrarrio/h3-rs` (built by `.github/workflows/container.yml` on
every push: `sha-<commit>`, the branch name, `latest` on main) holds the
`h3` binary with the CUDA and CPU backends and the three CUDA libraries it
loads; the NVIDIA driver comes from the host (R570 or newer).

```bash
# a service: the demo page and API on port 7860
docker run --gpus all -p 7860:7860 -v /data/h3:/w ghcr.io/zaitrarrio/h3-rs \
    serve --addr 0.0.0.0:7860 --variant draft --model-dir /w/h3 --variant-dir /w/plug4 --tables /w/plug4.tables
# a CLI
docker run --gpus all -v /data/h3:/w ghcr.io/zaitrarrio/h3-rs check --backend cuda
# a RunPod serverless worker (jobs: {"input": {"args": [...], "uploads": {"clip.y4m": "<presigned PUT URL>"}}})
docker run --gpus all ghcr.io/zaitrarrio/h3-rs worker
```

`--backend cuda` uses the GPU or stops with an error; `--backend auto`
(the default) takes CUDA when it works and the CPU otherwise.
`scripts/runpod/container.py` starts the image on a RunPod pod or
serverless endpoint.

## Tasks

[Task](https://taskfile.dev) is the local entrypoint for the commands CI runs.
`task` lists them.

```bash
task setup     # cargo fetch --locked
task doctor    # rustc, cargo, python3; notes if Vulkan or libnvrtc is absent
task check     # cargo check --workspace --all-targets --locked
task test      # cargo test --workspace --locked
```

`task test:lavapipe` is the CI WebGPU job (lavapipe, `H3_ALLOW_SOFTWARE=1`).
`task test:cuda` is `cargo test -p h3-cuda` with libnvrtc on
`LD_LIBRARY_PATH` (the pip wheel `nvidia-cuda-nvrtc-cu12==12.8.*`, or a
`.nvrtc` venv). `task test:tpu` runs the TPU backend's suite on jaxlib's XLA
CPU client (`pip install jax`); `task tpu:check` is the first-contact script
for a TPU VM (`docs/tpu.md`). `task dev` serves the synthetic engine at
`127.0.0.1:7860`. `task verify` runs check, the CUDA-feature check, the
workspace tests, and `web/build.py`.

## Layout

```
crates/h3-core    configs, packing (sequence layout, buckets, row timesteps), schedules (Euler, renoise, PDD, Regen),
                  RoPE tables, weights + manifests, quant (int8 / 4-bit / NVFP4), LoRA merging, VSA-H3 tiling,
                  memory plan, variant presets, the Backend trait
crates/h3-cpu     reference backend
crates/h3-wgpu    WebGPU backend (src/shaders/*.wgsl)
crates/h3-cuda    CUDA backend (src/kernels.cu, NVRTC + cuBLASLt)
crates/h3-model   H3 DiT, video VAE, audio VAE, TAEH3, latent upscaler, pipelines (T2VA / FL2VA / Ref2VA / PDD / renoise / Regen-2K), checker
crates/h3-text    Qwen3-VL conditioner (tokenizer, image / video preprocessing, presentation, model)
crates/h3-cli     the `h3` binary
web/              demo.html (served by `h3 serve`), landing page, site build
scripts/          Taskfile helpers (doctor, lavapipe and CUDA tests), reference fixtures, vast.ai and RunPod scripts, Pages deploy
Taskfile.yml      task setup / doctor / check / test / dev
docs/design.md    what runs where, what is fused, what is verified, what is next
```

`cargo test --workspace` runs everything (the WebGPU suite needs a Vulkan
driver: `apt install mesa-vulkan-drivers` gives lavapipe on a machine without a
GPU; set `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json` and
`H3_ALLOW_SOFTWARE=1`).

Weights are MiniMax's, FastVideo's, Pika's and NVLabs' under their own
licences; this repository holds none.

## Licence

The code is MIT-licensed (`LICENSE`). `crates/h3-tpu/src/pjrt/sys.rs` is
bindgen output of OpenXLA's `pjrt_c_api.h` and keeps that header's Apache-2.0
licence. The model weights are not covered: each keeps its publisher's licence.

DWD UltraFrame is AGPL-3.0-or-later and is not part of this repository: it
lives in its own repository and CLI, `zaitrarrio/h3-dwd`, which depends on
h3-rs (pinned to a commit). h3-rs depends on nothing AGPL and no feature
brings it in, so the MIT licence here covers every crate in this workspace.

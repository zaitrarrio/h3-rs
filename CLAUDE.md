# CLAUDE.md: h3-rs

State and invariants only; the reasoning is in `docs/design.md`.

- One op vocabulary (`h3_core::Backend`), five implementations. A new op
  means: CPU reference, WGSL kernel, CUDA kernel, MSL kernel, StableHLO
  lowering (`h3-tpu`), and a case in `h3-model/src/check.rs`, all in the
  same change.
- The CPU backend is ground truth. GPU code is trusted only after
  `h3 check --backend <b>` passes on that hardware. Both pass on an RTX
  A6000 (driver 570.195.03): CUDA 90/90 at 3e-2, WebGPU 90/90 at 1e-2
  (`docs/runs/2026-11-06-vast-a6000-first-gpu`). The WebGPU suite also runs
  on lavapipe in CI, including a forced-64-KiB-binding pass that exercises
  the row-chunked GEMM / head_split paths; CUDA kernels are NVRTC-compiled
  in `cargo test -p h3-cuda`. Neither has run on AMD / Apple. Metal
  (`crates/h3-metal`, `--backend metal`, `docs/metal.md`) is implemented
  and checks clean on Linux / darwin-target; `h3 check --backend metal`
  has passed on a **virtual Mac** only (WarpBuild macOS 26, Apple M2 Pro
  (Virtual) paravirtual GPU: 205 / 205, also with every attention call
  chunked), where the first real-weights Metal clip ran
  (`docs/runs/2026-12-11-warpbuild-mac-metal-real-weights`). A failed
  command buffer panics with the GPU's error (Metal drops it and every
  later one silently: a grey clip), attention runs `fw_attention_sg` in
  chunks under the GPU watchdog (`H3_METAL_ATTN_WORK`, `H3_METAL_BATCH`,
  `H3_METAL_ATTN_V1=1`). Not yet on Apple Silicon hardware
  (`docs/nomac-test.md`): Auto never picks Metal; it is explicit-only.
- Google TPU (`crates/h3-tpu`, `--backend tpu`, `--features tpu`,
  `docs/tpu.md`): a TPU is programmed only through XLA, so the backend is a
  StableHLO text emitter (`hlo.rs`, generic op form) plus a PJRT C API client
  (`pjrt/`, `sys.rs` is vendored bindgen output of `pjrt_c_api.h` 0.120;
  the header must be at least the plugin's version), one program per op and
  shape with offsets as runtime scalars, buffers swapped functionally and
  donated when uniquely held. bf16 activations and weights by default on a
  `tpu` platform (`H3_TPU_PRECISION`), attention's dots in f32, attention
  chunked over query rows (`H3_TPU_ATTN_MB`). **On a TPU**: an on-demand
  `v5litepod-1` (v5e) in us-south1-a, pip `libtpu` at PJRT 0.75: `h3 check
  --backend tpu` 205 / 205 in every `check.sh` pass (bf16 at 3e-2, plain /
  `H3_TPU_SYNC` / `H3_TPU_NO_DONATE` / `H3_TPU_ATTN_ROWS=5`; f32 at 2e-3,
  worst 4.5e-5) and torch parity in bf16 (5.1e-3 / 5.8e-3)
  (`docs/runs/2026-12-12-gcp-tpu-v5e-ondemand-highest`); a spot `v6e-1`
  (Trillium) passed bf16 205 / 205 before preemption
  (`…-gcp-us-east1d-v6e-spot-tpu`). f32 products carry `precision_config =
  HIGHEST` (`hlo.rs`, `precision`): a TPU's default multiplies f32 in one
  bf16 pass, which failed 74 f32 checks at 2–9e-3
  (`…-gcp-tpu-v5e-ondemand`) and the bridge's CPU client never shows. **Real
  weights once**: `h3-plug4` 480p from the public HF trees, `--weights bf16
  --stream-blocks --embeds` (prompt encoded on the TPU), one chip of an
  on-demand `v5litepod-4`: a clean clip with audio, 674 s of `generate`
  (denoise 85 s then ~32 s a step; 387 s of it XLA compiling 265 programs,
  the audio decoder 270 s of that), 117 GB host peak
  (`docs/runs/2026-12-12-gcp-tpu-v5e-real-weights-plug4`; the job is
  `scripts/tpu/jobs/plug4-draft.sh`, `H3_TPU_JOB`). On a spot `v6e-1`
  (Trillium, the H100-class chip with quota here), the same job at 480p and
  768p (`jobs/plug4-480p-768p.sh`): two clean clips; a steady forward
  20.6 s at 480p and ~144 s at 768p (4 forwards 147 / 645 s with the
  first's compilation), XLA compiling 549–557 s of each run, 116 GB host
  peak; a v6e is only 1.55× a v5e at 480p, so the step is not compute-bound
  (synchronous streaming, one program per op, attention's f32 `HIGHEST`
  dots at 768p), ~20× behind the Server Edition's 7.0 s
  (`docs/runs/2026-12-13-gcp-tpu-v6e-real-weights-plug4`). Jobs take
  weights from a mirror in the bucket when it has them
  (`gs://fastvideo-fast-video-517513/weights/`, 147 GB + the prompt's
  embedding; Hugging Face's CDN 429s repeated unauthenticated pulls) and
  stream `generate`'s stage lines into the log; spot v6e-1 is preempted
  within minutes more often than not (four of five nodes). Not yet on a TPU: f32
  parity, v5p / TPU7x, more than one device, a compile cache,
  any tuned speed. Through the bridge:
  205 / 205 checks (f32 at 2e-3, bf16 at 3e-2) and the torch DiT fixture (5.8e-7
  f32) on jaxlib's XLA CPU client through `scripts/tpu/xla_bridge.py`
  (`H3_TPU_BRIDGE`, CI job `tpu`, `task test:tpu`;
  `docs/runs/2026-12-12-sandbox-xla-bridge-tpu`); `libtpu` 0.0.54 opens and
  reports PJRT 0.119 but its `Plugin_Initialize` does not return off a TPU
  VM. Explicit
  only: Auto never picks it. VSA is masked dense attention: the coarse
  stage (tile means, per-region top-k with ties to the lower tile, pooled
  branch) and the masked fine stage both on the device, at a dense layer's
  cost. The 8-bit recipes (`attention_qk8`, VSA with `qk8` / `pv8`, the
  MXFP8 / NVFP4-W4A4 activation rounding of `linear`) run on the host
  reference (`Tpu::host_ops`, a warning per op): weights `bf16` there. One
  device per process (`H3_TPU_DEVICE=n`, unrun). On Google Cloud:
  `scripts/tpu/gce-run.sh ZONE TYPE [REF]` (a self-deleting VM; TYPE a
  Compute Engine machine type, `ct5p-hightpu-4t`, or a TPU API accelerator
  type, `v6e-1`, spot) and `scripts/tpu/hunt.sh` (zones in order until one
  has capacity), or `scripts/tpu/check.sh` on a VM (`task tpu:check`).
  Project `fast-video-517513`: the two front doors have separate offers
  and quotas (us-south1 has v6e only through the TPU API; v5p / TPU7x
  quota 0, v6e / v5e 16 chips per zone); its default compute account has
  no roles, so VMs run as `h3-rs-tpu-check@` (TPU admin, object user on
  `gs://fastvideo-fast-video-517513`, where results go); the TPU API needs
  the full scope URL, has no max-run-duration (the VM arms its own delete)
  and no serial console (the log streams to the bucket); the VM clones over
  HTTPS. Capacity on 2026-12-12: spot v6e only in us-east1-d; on-demand
  v6e nowhere in the US (no capacity, quota 0, or "no permission" in
  us-east1-d / us-central1-b); on-demand v5e in us-south1-a. The TPU API boot disk is a fixed 100 GB: a
  real-weights job keeps the weights in a tmpfs (encoder first, deleted
  after encoding), so it needs ≥ 176 GB of host RAM (`v5litepod-4`,
  `v6e-1`; not `v5litepod-1`, 48 GB).
- No speed claim without a measurement on named hardware (card, driver,
  power limit) recorded under `docs/runs/`. 1344×768×124, VSA 0.8, per
  block / per real FastH3-V2 forward: RTX A6000 470 ms / 25.1 s (int8), L40S
  230 ms / 11.9 s, RTX PRO 6000 Max-Q (300 W, sm_120) 185 ms / 9.6–10.1 s
  (bf16 and int8 alike; Trim NVFP4 8.2–8.6 s). Video decode 11.9 s for
  124 frames (GPU-bound, 1.53 s per chunk; was 20.5 s with half host-side),
  audio decode 0.24 s. The Max-Q runs the denoise power-capped at ~1.4 GHz
  (3.09 GHz boost): its per-block number is 197 ms sustained vs 185 ms in a
  cold bench, and fastvideo-rs's 600 W Server Edition is not comparable
  without that caveat. WebGPU 7.6 s/block on the A6000. `H3_PROFILE=1`
  prints a kernel table per stage of `generate`
  (`docs/runs/2026-11-07-vast-pro6000-clips`, `…-pro6000-decode`).
  **RTX PRO 6000 Server Edition (600 W, 2.2–2.4 GHz under load, the card
  class fastvideo-rs measures on)**: bf16 126 ms / block, 6.3 s per forward,
  V2 clip denoise 50.6 s, decode 8.9 s, audio 0.19 s; `--weights mxfp8`
  110 ms / block and clip denoise **45.0 s** before the FFN-up split
  (fastvideo-rs's MXFP8 recipe: 45.8 s), 96.5 ms / block after it (clip not
  re-measured), peak 41 GB (`docs/runs/2026-11-07-vast-pro6000-server-mxfp8`).
  **RTX 5090 (32 GB, 600 W on RunPod)** against ComfyUI's template on
  the same card class, prompt, canvas and seed (the h3-speedups page,
  `docs/runs/2026-11-13-runpod-5090-vs-comfy`): the V2 recipe does not
  fit resident (OOM at 31.7 GB), streamed with page-locked weights it
  runs 6.45 s per forward, denoise 52.0 s + decode 6.1 s against
  ComfyUI's 54.1 s total / 45.2 s sampler (7 % behind, on a pod whose
  pageable forward was 7.2 s; a faster pod ran the pageable path at
  6.6 s); FastH3 v1 4-step 30.1 s against 33.3 s (ahead); the 15 s clip
  (362 frames) 208.9 s against 213.6 s (ahead) at 31.2 GB peak; the raw
  model at 25 dense euler steps 13.2 s per step bf16, 9.95 s with
  `--qk8`, against ComfyUI's 6.8 s. With FP8 P·V (`--pv8`,
  `docs/runs/2026-11-13-runpod-5090-fp8-pv`, the slower 5090 pod kind:
  its bf16 base step is 13.9 s, pod-3 numbers in parentheses): V2 forward
  6.46 s (6.11), denoise 52.0 s (49.2) + decode 6.6 s against 54.1 /
  45.2 s; dense base step 8.66 s (7.84) against 6.8 s, the attention
  call 82 ms, 52 % of the step. **With the streaming fixes and the QKV
  split** (`docs/runs/2026-11-13-vast-5090-streaming-gemm`, a 600 W
  Vast 5090 of the faster kind, driver 595.91.07, clips byte-identical
  to the released binary's): V2 forward 6.26 → **5.32 s**, denoise
  **42.6 s** + decode 6.3 s = **48.9 s**, ahead of ComfyUI's 45.2 s
  sampler / 54.1 s total; every block MXFP8 as well 4.9 s per forward,
  39.2 / 45.5 s (the usual 22 dB band, off by default); dense base step
  8.41 → **7.72 s** against 6.8 s (7.34 s with every block MXFP8), the
  25-step denoise 193 s against the 169 s sampler. The GPU now idles
  ~0.2 s per V2 forward; what remains against ComfyUI's dense step is
  the MXFP8 GEMMs (565 TFLOP/s) and the five bf16 edge blocks. With the
  dense steps of a VSA run through the dense kernel
  (`docs/runs/2026-11-14-vast-5090-dense-steps`, a 575 W 5090, driver
  615.71.09): the raw model at ComfyUI's block-sparse row (keep 10 %, 5
  dense first steps) **130.9 / 123.9 s against 131.4 / 122.7 s**, at
  parity; 3 dense first steps 124.0 / 116.8 against 118.0 / 109.6 s; V2
  at ComfyUI's budget 44.7 s denoise (dense steps 8.1 s, sparse 4.6 s),
  still behind V2 at keep 20 % (42.2 s), which stays the recipe.
- No host wait in the step loop (fastvideo-rs's lazy step events,
  `docs/perf/h3-denoise-graphs.md` there): small compute-stream uploads and
  every `write` go through a pinned ring (ltx-rs's, 128 MB, sources ≤ 32
  MB, checked before the prefetch bounce buffer; `H3_CUDA_NO_PIN=1` turns
  both off) instead of a pageable copy + stream sync each, and the
  `generate` / `regen2k` loops record an event per step (`Backend::mark`,
  `clock::StepClock`; `H3_STEP_SYNC=1` restores the sync per step). The
  chunked sampler draws its fresh noise before reading the pass back (same
  draws, same order). On an RTX PRO 6000 Server Edition (`docs/runs/2026-12-10-runpod-pro6000-lazy-steps`):
  LongLive-H3 clips byte-identical with and without both switches; V2's
  `H3_STEP_SYNC=1` alone byte-identical, `H3_CUDA_NO_PIN=1` flips a
  first-call MXFP8 whole / split choice (49.8 dB) and is byte-identical
  with `H3_CUDA_MX_SPLIT_MIN` set; denoise unchanged (35.9 s), V2 decode
  6.1–6.2 s against 6.8–7.4 s without the ring; 205 / 205 checks, also
  under `H3_STREAM_STRESS=1`. Measured and not kept: a head_split with
  four channels per lane (`hd = 128`) ran 0.748 against 0.759 ms per V2
  call (~1 TB/s already), 0.08 s of the denoise
  (`docs/runs/2026-12-10-runpod-pro6000-round2`): a gain there needs the
  QK norm and RoPE in the QKV GEMM's epilogue.
- MXFP8 (`--weights mxfp8`, `quant::Mxfp8`): W8A8, E4M3 codes with one E8M0
  scale per 32 input columns in cuBLASLt's `VEC32_UE8M0` swizzle
  (`mx_scale_offset`, rows padded to 128, groups to 4), the E4M3 / E8M0
  twins bit-exact with Sol-H3 / fastvideo-rs. `WeightQuant::for_block`
  keeps blocks 0–1 and the last three in bf16. The CPU reference rounds the
  bf16 activations the same way (`Mxfp8::round_rows`) before its f32 GEMM;
  WebGPU (`mx_act.wgsl`) and pre-Blackwell CUDA (`H3_CUDA_NO_FP8=1` too)
  emulate exactly, sm_100+ runs cuBLASLt FP8 with the bias (+ tanh-GELU)
  epilogue. The first call on each shape times cuBLASLt's candidates
  (`H3_CUDA_LT_NTH=i` forces one); the `n=28672` FFN-up shape runs at 355
  TFLOP/s with every candidate (the others at ~750), so GEMMs with
  large shapes may run as two row-slice GEMMs (`H3_CUDA_MX_SPLIT=p`): on
  the Server Edition the FFN-up 32.9 → 15.1 ms, the forward 110 →
  96.5 ms per block (4.83 s), the QKV shape no gain; on an RTX 5090 the
  QKV shape 23.0 → 13.2 ms too (V2 forward 5.70 → 5.32 s). The slices
  round like the whole GEMM (candidate pinned, clips byte-identical), so
  each shape's first call times whole against split, both tuned, and
  keeps the faster (`mx_choice`; `H3_CUDA_MX_SPLIT_MIN=n` forces the
  rule). On the 5090 it picks the split for the QKV and FFN-up shapes (22.2 → 12.5 ms, 31.1 → 17.7 ms) and only with a 10 % margin: a 0.2 ms shape that measured the same either way split in one run and not in another, and its slices do not round like its whole GEMM. A plain per-tensor-scaled FP8 GEMM of the same shape (timed under `H3_STALL=1` on the first call) runs 18.1 / 25.4 ms whole: the block scaling costs ~25 %, the split saves ~46 % with it kept, so a per-row FP8 weight format is not worth building (`docs/runs/2026-11-14-vast-5090-dense-steps`). Stored form: `h3 quantize --weights mxfp8 [--skip-adaln]` writes
  `<key>.weight.mx8` (E4M3 codes) + `.mxs` (swizzled scales), edges plain
  (`for_layer_key`); the V2 tree becomes 25.6 GB in 117 s and loads in 104 s
  against 202 s for bf16. `--decoder-weights mxfp8` puts the video
  decoder's block linears in MXFP8: 51.3 dB against the bf16 decode (the
  gate fastvideo-rs used), decode 9.75 → 7.5–7.9 s on a 600 W card. A clip
  with the split, the stored file and the MXFP8 decoder on the Server
  Edition (`docs/runs/2026-11-08-vast-pro6000-server-best`, the
  comparable card: bf16 bench 6.24–6.28 s per forward): **denoise 38.9 s,
  decode 5.6 s, 45.0 s after load, 37.9 GB** against bf16's 50.0 / 8.2 /
  58.7 s and fastvideo-rs's 45.8 s denoise; with `--vsa-qk8 --pv8` and the
  tables, on RunPod's Server Edition from the staged volume
  (`docs/runs/2026-11-14-runpod-6000s-probe-bug`, `fixcheck/`): **denoise
  36.6 s, decode 5.7 s, 42.9 s after load, 39.6 GB resident** (streamed
  37.1 s at 18.7 GB, byte-identical). `H3_MXFP8_ALL_BLOCKS=1`
  quantizes the edge blocks too (−1.2 s, same PSNR band; off: the recipe's
  edges are calibrated). The cuBLASLt candidate timing makes two runs
  differ at the rounding level (`H3_CUDA_LT_NTH=i` pins it). Measure on a
  Server Edition whose bf16 bench forward is ~6.3 s: a Workstation Edition
  box ran 7.0 s, the Max-Q 9.6–10.1 s, and numbers across them do not
  compare.
- Decode host path: tiles are decoded one ahead of their download, each
  chunk's stitch / finish runs on a thread while the next chunk's kernels
  proceed (`on_chunk` stays in order; the first profiled decode table
  therefore holds two chunks), the stitch / chunk finish / 8-bit conversion
  are row-parallel (rayon) and tested against the sequential reference; the audio upsampler's crop is
  the transposed conv's `pad` (symmetric) with ×ratio in the filter. Keep
  `cargo test -p h3-model --release -- --ignored host_decode_chunk_timing`
  under ~0.2 s per chunk.
- CUDA attention kernels (all 97/97 on an L40S): dense attention runs v2
  (`attn_mma2_body`, 32 rows per warp, 128-row blocks; `H3_CUDA_ATTN_V1=1`
  for v1). The VSA fine stage runs `vsa_fine3_body` variant d (16 rows per
  warp, 32-key chunks, K/V double-buffered a chunk ahead, Q fragments
  resident, swizzled 32 KB staging, 168 registers, three blocks per SM);
  `H3_CUDA_VSA_FINE=v1|a|b|c` select the others, `H3_CUDA_VSA_PAIR=1` the
  two-tiles-per-block body, `H3_CUDA_VSA_COARSE1=1` the one-query-tile
  coarse kernel. `--vsa-qk8` (INT8 Q·Kᵀ, SageAttention's recipe: K shifted
  by its per-head mean, one int8 scale per head × 64-row tile, `mma.s8`
  k32 steps, bf16 P·V; CPU oracle `vsa::qk8_round`, WebGPU emulates) runs
  `fw_vsa_fine3e` (`H3_CUDA_VSA_FINE=f` the 4-blocks-per-SM twin, slower):
  on the 600 W Server Edition the fine stage goes 35.4 → 29.2 ms per call
  plus 1.5 ms of helpers (two-stage K mean 0.44 ms, single-read quant
  1.08 ms), the MXFP8 forward 4.79 → 4.54 s, the V2 clip denoise 39.2 →
  **37.2 s** (total after load 45.4 → 43.6 s); 17.5 dB against bf16
  attention, the MXFP8-vs-bf16 band, same scene, no artifacts
  (`docs/runs/2026-11-08-vast-pro6000-server-variants`); with FP8 P·V as
  well the fine stage is 24.1 ms per call and the stored-file clip
  37.8 → 36.6 s denoise (`…-11-14-runpod-6000s-probe-bug`). Opt-in like
  `--weights mxfp8`. The fine stage is instruction-issue and occupancy bound,
  not memory bound: sharing gathers across tiles and halving shared-memory
  reads gained nothing, the instruction diet (hardware bf16 cvt, scale in
  the exp FMA, mask skipped on full chunks, ldmatrix K, conditional
  rescale) and the third block per SM took it from 87 to 66.5 ms per call
  (`docs/runs/2026-11-07-vast-l40s-vsa-phases`). Read the SASS before
  guessing: `H3_PTX_OUT=f cargo test -p h3-cuda dump_ptx`, then `ptxas -v`
  (pip `nvidia-cuda-nvcc-cu12`) and `nvdisasm` (NVIDIA's apt `.deb`).
  Q fragments must never be re-read from L1 per mma (2.5× slower).
  Dense attention has the same INT8 Q·Kᵀ path (`--qk8`, the `--vsa-qk8`
  flag; `Backend::attention_qk8`, `Attention::Dense { qk8 }`): one scale
  per 64-row tile of Q and of mean-shifted K (`vsa::attn_qk8_round` is the
  oracle; WebGPU `attn_qk8.wgsl` emulates; CUDA `fw_attention_qk8_{64,128}`
  stages int8 K in the `attn_mma2` structure, `fw_attn_qk8_quant` + the VSA
  K-mean kernels prepare the codes). 127 checks with its cases (CUDA on a
  5090 at 7e-3–2e-2 of the oracle). On the 5090 the dense base step goes
  13.2 → 9.95 s (attention call 181 → 112 ms, 72 % → 61 % of the step),
  the 25-step clip 330 → 249 s; PSNR 20.5 dB against the bf16-attention
  clip (same scene, the 8-bit band), ComfyUI's Kitchen int8 step is 6.8 s
  (`docs/runs/2026-11-13-runpod-5090-vs-comfy`, pod 3). Opt-in.
  FP8 P·V on top of either INT8 path (`--pv8`, implies the INT8 Q·Kᵀ;
  `Attention::{Dense, Vsa} { pv8 }`, `VsaSpec::with_pv8`; the recipe is
  `docs/design.md` 7c): V minus its per-head mean as E4M3 codes with one
  scale per KV head (`vsa::attn_v8_round`), the row maximum rounded **up
  to an integer in log2 units** so the kernels' running rescales are
  exact powers of two and round P like the oracle's final maximum,
  `p = exp2(s − ⌈m⌉ + 6)` rounded to E4M3 for the product and exact for
  the denominator (`vsa::attention_pv8_reference`, `PV8_SHIFT`); V is
  transposed once per call into `[d][keys]` in mma B-fragment order
  (`fw_attn_v8_quant` + `fw_attn_v8_max`, VSA in tile-slot order) so the
  P·V half is one k32 FP8 mma per 32 keys with `ldmatrix.x2` and no
  shared-memory transpose. Kernels `fw_attention_pv8_{64,128}` and
  `fw_vsa_fine3g_mma{64,128}` (`H3_CUDA_VSA_FINE=g`), sm_89+
  (`cvt.rn.satfinite.e4m3x2`); WebGPU emulates (`attn_pv8.wgsl`, the
  V codes from `attn_qk8.wgsl`, the VSA fine stage in `flash.wgsl`). 153 checks (CUDA: 143 / 143 on an RTX 4000 Ada, 153 / 153 after the
  streamed-equals-resident cases,
  sm_89, after the checker fix below; the dense pv8 cases at 3e-3). Head
  sizes without an FP8 kernel (not 64 / 128) run the host oracle on CUDA,
  dense and VSA alike (`CuVsa::host_pv8`); pre-sm_89 cards warn and run
  bf16 P·V. On the 5090
  (`docs/runs/2026-11-13-runpod-5090-fp8-pv`, the slower pod kind): the
  dense call 119.5 → **82.1 ms** (1.46×), the dense base step 10.35 →
  **8.66 s** (pod 3: 7.84 s; ComfyUI 6.8 s), the 25-step denoise 258 →
  216 s, 24.7 dB against bf16 attention (`--qk8` alone 22.1 dB); the VSA
  fine stage 34.2 → **27.6 ms** per call (+1.3 ms of V helpers), the V2
  forward 6.46 s (pod 3: 6.11), denoise 54.4 → **52.0 s** (51.5 →
  49.2), 21.7 dB against the `--vsa-qk8` clip; +576 MiB (V2) / +160 MiB
  (base) of V staging. Opt-in like `--qk8`. The checker gives the pv8
  cases bf16-representable inputs (the device rounds uploads to bf16,
  and E4M3 codes taken from f32 and from bf16 values differ one time in
  32) and the oracle reports where its P rounding sits within a few f32
  ulps of an E4M3 boundary, so a kernel is not charged for a flip its
  own exp2 produces; without both, the pv8 cases sit at 2–3.4e-2 of the
  oracle on a 5090 and one of them crosses 3e-2.
- `--stream-blocks` (small cards): block weights stay in host memory in
  their device form; the DiT uploads block l + 1 on the backend's side
  queue while block l computes (`Backend::prefetch_begin / end / wait /
  release`, a non-blocking CUDA stream with events ordering the frees; two
  blocks resident). Byte-coded weights upload as bytes: the old path
  re-encoded them on the CPU each step and copied on the compute stream
  (5090: V2 forward 15.4 → 6.6 s, V1 14.4 → 6.0 s, dense base 21.3 →
  13.2 s; clips byte-identical, `h3 check` has streamed twins of the DiT
  cases). Streamed weights are page-locked at load (`pin_host`:
  `cuMemHostRegister` on the whole pages *inside* each buffer only,
  page-rounded ranges locked neighbours and broke every later copy; a
  guard per range lives in the DiT ahead of its blocks and unlocks on
  drop) and the small uploads of a prefetch go through a 64 MB pinned
  bounce buffer, so no copy of a prefetch waits on the side stream: on the
  5090 the V2 forward 7.2 → 6.45 s and the 15 s clip's 27.2 → 23.8 s on
  one pod, 127 / 127 checks either way; a pinned staging ring (memcpy of
  the whole block) had measured nothing and was removed.
  `H3_CUDA_NO_PIN=1` compares. A 24 GB RTX 4090 (450 W, PCIe 4 ×16,
  driver 595.99.02) streams V2 at 1344×768×124 in 19.1 GB, the GPU
  waiting 0.6 ms per block: forward 13.4 s, denoise 107 s, 125.7 s with
  decode, bf16 weights (MXFP8 is emulated on sm_89 and costs 2.6 s of
  decode for nothing); 170 / 170 checks there plain, `H3_STALL=1` and
  under stress (`docs/runs/2026-11-14-vast-4090-24gb`). The prefetch fence must outlive
  `prefetch_wait`: `prefetch_begin` synchronises it on the host before
  the bounce buffer is reused, and taking it early let the next block's
  small copies overwrite slots still queued on the copy stream (clips
  black on three hosts, byte-identical on one, 29317cb; the 4090's PCIe 4
  link gains nothing from pinning: 14.8 s either way). The fences are a
  FIFO (`H3_PREFETCH_DEPTH=2` keeps two prefetches in flight) and each is
  popped exactly once in `prefetch_wait`; keeping the only entry made
  every block after the first wait on the previous block's fence
  (3eb1d82 → c0a807e: clips differed between depth 1 and depth 2). The
  checker compares every streamed tiny-DiT forward with its resident
  twin **exactly** (`streamed == resident`), and `H3_STREAM_STRESS=1`
  zeroes, delays 5 ms and then copies each prefetch so a wrong wait reads
  zeros: a build with the FIFO bug fails those cases under stress and
  passes without it (`docs/runs/2026-11-13-vast-5090-streaming-gemm`).
  Streamed native-precision blocks (the five bf16 edge blocks of the
  MXFP8 recipe) are kept on the host as bf16 bytes and page-locked
  (`HostWeight::Bf16`, `Backend::weight_bf16`, only where
  `Backend::bf16_weights`): as f32 they cost a host-side conversion and
  a synchronous pageable copy per block per step, ~1.6 s of a V2 forward
  and ~1.3 s of a dense base step on a 5090, while the GPU never waited
  on the fence (`H3_STALL=1` prints the compute-stream wait, the copy
  windows and a 56 GB/s pinned h2d probe). The forward is then
  compute-bound and
  5090 pods differ by ~8 % through their clocks under the 575 W limit
  (median 2445 MHz on the slower kind; the link runs PCIe 5 × 8; a Vast
  box at 550 W ran a median 2055 MHz and 15–20 % slower kernels).
  `--steps N` sets the base model's uniform Euler ladder (ComfyUI's
  25-step template); distilled variants refuse it.
- NVFP4 on CUDA stays 4-bit on the device (codes + E4M3 scales, expanded
  into the bf16 scratch per GEMM like int8 / int4): the 42-block Trim runs in
  24.3 GB peak on an L40S; expanding at load needs 36 GB and OOMs a 48 GB
  card. WebGPU still expands NVFP4 to f16 pairs at load. `H3_NVFP4_A4=1`
  runs W4A4 instead (ComfyUI's recipe for these files): per GEMM call one
  tensor scale from the activations' maximum (`2688 / amax`), an E4M3 scale
  per 16 values and E2M1 codes rounded to nearest even
  (`Nvfp4::round_rows` is the oracle; `nvfp4_block` fixes the f32 operation
  order the kernels repeat, `__fdiv_rn` / `__fmul_rn` on CUDA). sm_100+
  runs cuBLASLt's block-scaled FP4 GEMM (`CUDA_R_4F_E2M1`, `VEC16_UE4M3`,
  weights uploaded low-nibble-first in the scale tile layout) with alpha /
  beta as device pointers, so the maximum never reaches the host; older
  cards and declined shapes round into bf16 and expand; WebGPU emulates
  (`nv_amax.wgsl`: a two-level max, no atomics; `nv_act.wgsl`). Server
  Edition, Trim 1344×768×124: denoise 43.3 → **24.7 s** (1.75×), 14.6 dB
  from W4A16, clean (`docs/runs/2026-11-24-runpod-validate`). Opt-in for
  ComfyUI / ModelOpt files; FastVideo's own NVFP4 exports (the QAD
  releases, below) run W4A4 by default, `H3_NVFP4_A4=0` keeps W4A16.
- Rentals: filter offers on `compute_cap ≥ 800` (a V100 was rented once by
  mistake) and arm the destroy timer on the box (`nohup setsid … sleep …
  DELETE /api/v0/instances/<id>/` with the instance key) plus a final
  self-destroy command: a timer in the controlling session dies with it.
  RunPod (`scripts/runpod/`, same R2 command channel): the EU network
  volume `fv-weights-h3-ltx-500` (1800 GB by 2026-12-14, 1.5 TB used,
  EU-RO-1, shared with fastvideo-rs, add-only, `/workspace/weights/<tree>/`
  with `.complete` / `.fv-revision` / `.fv-source`) holds h3-base,
  h3-ref2va, h3-8step (V2), fasth3-omni-8step-v1, fasth3-trim-8step, the
  4-step LoRA, pika-h3-flex, open-h3-regenerate-2k, longlive-h3, the
  quantized releases (fasth3-trim-8step-fp8, fasth3-qad-v2,
  fasth3-omni-fp8, fasth3-omni-nvfp4-qad, since 2026-12-14), the stored
  MXFP8 V2 (`h3-8step-mxfp8/`), the fox assets and older tables
  (`/workspace/h3-rs/`), and every preset's AdaLN tables under
  `weights/h3-rs/tables/<folder>/` (below)
  (`docs/runs/2026-11-12-runpod-volume-fill`,
  `docs/runs/2026-12-14-runpod-pro6000-adaln-tables`).
  `fasth3-trim-8step-nvfp4/` there is no longer the ComfyUI single file
  (since 2026-12-03 a FastVideo-layout tree without `.complete`; the file
  is in `fasth3-trim-8step-nvfp4.broken-2026-12-03/`): take it from R2. It is a FUSE network
  filesystem that `cp` reads at 0.8 GB/s per stream (1.9 GB/s with
  eight) but the mmap loader pages at 0.2 GB/s, so **stage the trees a
  run needs onto the container disk** (`H3_STAGE="TREE[:SUB,…] …"` at
  boot, `stage` in a command; size the disk at `rp.py create`): the V2
  recipe stages in 70 s and then loads in 47 s + 86 s prompt against
  122 s + 195 s from the volume, 114 s ahead from the first run
  (`docs/runs/2026-11-13-runpod-pro6000-stage`; `madvise` readahead in
  the loader measured slower there and is opt-in, `H3_MADVISE=1`).
  Fetches write the volume at ~300 MB/s; clip times are unaffected either
  way. Pods self-terminate through the
  REST API, GraphQL when that fails (pods often cannot resolve
  rest.runpod.io) (the boot's `terminate`, which uploads the running command's
  output first and logs which path answered; `H3_POD_HOURS` backstop) with
  the pod-scoped `RUNPOD_API_KEY` RunPod injects, which terminates its own
  pod through GraphQL. Pods get **no account key**: one passed in the pod's
  env replaced the pod-scoped key, and RunPod answers an account key from
  inside a pod with 401 `{"error":{}}` (every self-terminate failed that way
  until 2026-11-24; `docs/runs/2026-11-24-runpod-validate`). From the agent
  sandbox create pods with `scripts/runpod/pod.py` (GraphQL, retries while
  out of stock). Parallel `pread` instead of the mmap (`H3_PREAD=1`,
  `SafetensorsDir::bytes`) did not pay from the volume: a cold 25.6 GB load
  107.9 s against the mmap's 89.1 s, on two pods
  (`docs/runs/2026-11-24-runpod-parity`; caches cannot be dropped in a pod);
  staging is what pays. EU-RO-1 stock is intermittent
  for every card: hunt with a retry loop, never two pods on the volume at
  once. Without the volume (`pod.py GPU - - …`: no volume and no
  `dataCenterId`, any data centre with stock) the boot fetches the
  `H3_R2="TREE[@REV][:SUB,…] …"` trees from `fv-weights/weights/<TREE>/`
  (the newest revision folder unless pinned; folders wrapping one more
  folder are nested trees) onto `/w/<TREE>` with weights-rs's `weights
  plan -j 32` before READY, curl per file if that fails
  (`scripts/runpod/README.md`); a mounted `/workspace/weights` means the
  volume path, unchanged.
- WebGPU binds any activation over `max_storage_buffer_binding_size` (2 GiB
  on NVIDIA; the fused QKV is 3.3 GB at 38k tokens) as aligned row
  sub-ranges in `linear` / `head_split`; the FFN chunk is capped by
  `Backend::max_buffer_elems`. Any new op that touches a `[tokens, ≥ 14k]`
  activation needs the same treatment.
- Checkpoint formats: the FastVideo HF trees (`transformer/` shards +
  `fastvideo_inference.json`, which overrides the preset) and ComfyUI's
  single-file H3 layout (`weights::ComfySource`, detected by
  `video_patch_proj` + `blocks.0.attn.qkv_proj`): fused `qkv_proj` row
  thirds, `mlp.fc1` is `[gate | value]` (Diffusers: `[value | gate]`),
  `comfy_quant` NVFP4 = codes U8 with the **first code in the high nibble**
  + E4M3 scales in the 128×4 block layout + `weight_scale_2`, and
  `adaln_t_table [grid, rank]` instead of the time embedder (lerp at
  `t·(grid−1)`, no SiLU). NVFP4 block scales (FlashInfer, Comfy) are torchao's
  `to_blocked`: `Nvfp4::swizzled_index`; the old formula was the identity
  and loaded garbage scales. FlashInfer / compressed-tensors put the first
  code in the low nibble (`Nvfp4.first_high`). A stored format decides what
  the device gets (`--weights` cannot re-quantize an NVFP4 file).
- FastVideo's quantized FastH3 releases (presets in `h3_core::variant`,
  2026-12-14): `fasth3-trim-bf16` (Trim-8-Step, `--weights mxfp8` too),
  `fasth3-trim-fp8` (Trim-8-Step-FP8), `fasth3-qad-v2` (QAD-v2: 50 blocks,
  NVFP4), `fasth3-omni-fp8` and `fasth3-omni-nvfp4` (Omni-FP8,
  Omni-NVFP4-QAD; `transformer_ref`, Ref2VA). Trim, Trim-FP8 and QAD-v2
  decode with their own `vae/` (LynnReal's lightweight 26-block VAE, bf16;
  `Variant::variant_vae`, read from `--variant-dir/vae`); the Omni ones
  with the base VAE. Formats:
  - FP8 per channel (`Stored::Fp8Row`): `<m>.weight` F8_E4M3 `[out, in]` +
    `<m>.weight_scale` F32 `[out, 1]`, dequantized at load (a W8A16 file;
    then `--weights` applies as to bf16). The release's quantizer is f32
    `scale = max(amax_row / 448, 1 / (448·512))`, `code =
    e4m3_satfinite(w / scale)` (`Fp8Row::quantize`), byte for byte against
    real Trim-FP8 rows (`h3-core/tests/fastvideo_fp8.rs`, fixtures cut from
    0a358bc / Trim 9edcb65); FastVideo's online `convert_model_to_fp8`
    (a bf16 division) is not it. The releases' FP8 per-token activations
    are not run.
  - FastVideo NVFP4 export (`::_nvfp4_weight` low nibble first,
    `_weight_scale` 128×4 swizzled, `_nvfp4_alpha`, `_weight_global_sf`,
    `_nvfp4_input_global_sf` on `ff.fc_in` / `fc_out`): no value / gate swap
    (QAD rows against FastH3-8-Step-V2's: 0.996 correlation unswapped).
    W4A4 with the release's fixed activation scales (`Nvfp4::act_scale`,
    `quant::nvfp4_fixed`: encode 1 on the attention linears, the stored
    `input_global_sf` on the FFN's; decode = 1 / encode), not the per-call
    maximum. A fused QKV keeps one tensor scale per part
    (`Nvfp4::row_alpha`, longlive-rs's rule): CUDA runs one cuBLASLt FP4 GEMM
    per part (parts start on a 128-row tile, else the emulation), WGSL / MSL
    / StableHLO pass the fixed scale through. `check` holds parts and fixed
    scales (W4A16, W4A4 at encode 1 and 3.7): run on the CPU, lavapipe and
    CUDA; on Metal (CI's macOS runner) the encode-1 W4A4 cases failed at
    3.5e-2 until `e4m3_decode` built its power of two by bitcast instead of
    `exp2` (fast math is not exact there, and a unit encode scale puts many
    values on E2M1 ties); TPU unrun. Those
    cases draw from their own `Rng`: drawing from the shared one moved every
    later case's inputs, and eight f32-input VSA cases (tile128 d64, tile64
    d128) then failed on CUDA at 0.2–0.8. Not a kernel bug
    (`docs/runs/2026-12-14-local-vsa-near-tie`): those draws hold a near-tie
    at a region's top-k cutoff (tile scores 0.012530 / 0.012520), CUDA
    selects from bf16 Q / K, which swaps the two tiles, and the CPU oracle
    fed the same bf16 Q / K gives CUDA's numbers to the digit (lavapipe,
    f32, passes them). `vsa_sweep` replays those draws and three more seeds
    with Q / K rounded to bf16 (both sides select from the same values);
    an f32-Q/K sparse VSA case can fail a bf16 device on a tie, so give a
    new case its own `Rng` and bf16 Q / K. On an RTX PRO 6000 Server
    Edition (595.112.07, 600 W) `h3 check --backend cuda` passes 259 /
    259; the probe fails only the replays against the f32-Q/K oracle
    (`gpu-check.log`, `gpu-probe.log`). Metal runs the sweep's qk8 cases
    at 1e-2 (`h3-metal/tests/conformance.rs`, cause open).
  Release decoders (`--vae-decoder FILE|DIR` on `generate` / `regen2k` /
  `serve`, replacing the VAE's own decoder; `vae.rs` `load_release_decoder`,
  `weights::DecoderFile::detect`): Trim's INT8 ConvRot LynnReal
  (`minimax_h3_video_vae_int8_convrot.safetensors`, Kijai's
  `int8_tensorwise` + `convrot`: rows Q8 with one scale each over W·H, H the
  normalised 256-point Hadamard, applied to the activations in the decode
  loop; fused per-head `to_qkv`, `ff.w1` `[gate; value]`; `post_quant_conv`
  from the dense `vae/` beside it; a directory open skips the file) and
  Omni-NVFP4-QAD's NVFP4 decoders (`vae_decoder_nvfp4{,_fast}/
  decoder-nvfp4.safetensors`, `fastvideo_h3_decoder_nvfp4_packed_v1`: 36 /
  8 blocks, swizzled scales, W4A4 at a unit activation scale, its own
  `post_quant_conv`). The NVFP4 text encoder (QAD-v2's `text_encoder/`,
  `--encoder-weights nvfp4 [--encoder-nvfp4 DIR]`) is the text-encoder
  bullet's. Held to the release's layout by fixtures cut from the real files
  (`h3-core/tests/fastvideo_encoders.rs`). On the Server Edition
  (`docs/runs/2026-12-14-runpod-pro6000-encoders`; `vae-roundtrip` of a
  QAD-v2 clip, 124 frames at 1344×768, the base VAE's latents): released
  8.6 s, LynnReal bf16 6.7 s (41.5 dB from released), INT8 8.3 s (56.6 dB Y
  from LynnReal bf16: expanded per GEMM, no int8 tensor cores), NVFP4-36
  5.7 s (41.8 dB), NVFP4-8 2.4 s (31.0 dB), fast VAE 3.1 s (35.2 dB), TAEH3
  2.0 s (27.4 dB), all clean; TAEH3 previews run clean on QAD-v2 (LynnReal
  family) and Omni (base family). Not run: the releases' int8 activations,
  the `.pt` AdaLN tables (h3 computes its own). Published to R2 `fv-weights/weights/<tree>/<HF rev>/`
  (`fasth3-trim-8step-fp8`, `fasth3-qad-v2`, `fasth3-omni-fp8`,
  `fasth3-omni-nvfp4-qad`; `transformer[_ref]/`, `fastvideo_inference.json`,
  `sha256.txt`, and for Trim-FP8 / QAD-v2 the LynnReal `vae/` (bf16 only);
  Trim bf16 was already `fasth3-trim-8step/`); on the EU volume since
  2026-12-14. RTX PRO 6000 Server Edition, 600 W, 595.112.07,
  1344×768×124, seed 7 (`docs/runs/2026-12-14-runpod-pro6000-quant-releases`):
  Trim bf16 denoise 42.9 s (8 × 5.3–5.4 s), decode 7.7 s, peak 48.4 GB;
  `--weights mxfp8` 33.8 s, 35.6 GB; Trim-FP8 42.9 s, 48.4 GB (W8A16:
  Trim bf16's forward; `Fp8Row::dequantize` through a code table on every
  core, Omni-FP8 loads in 75 s against 259 s per element); QAD-v2 W4A4
  29.3 s (8 × 3.6–3.8 s), 27.8 GB, W4A16 52.7 s; Omni Ref2VA (fox image)
  FP8 115.2 s (8 × 14.1–14.6 s), 60.2 GB, NVFP4-QAD W4A4 84.3 s
  (8 × 10.4–10.6 s), 32.6 GB. All clean, the same fox; 14–18 dB Y between
  recipes (other samples of the scene). CUDA `check` 211 / 211.
- The reference is FastVideo's `pipelines/basic/minimax_h3` (+ `pika_h3_flex`,
  `open_h3_regenerate_2k`) and the released configs. Checkpoint contracts that
  are easy to get wrong: channel-major patch features (`patchify`), the
  `value, gate` halves of every SwiGLU `fc_in`, per-head `norm_q/norm_k`
  `[128]`, rotate-half RoPE over the first 96 of 128 channels, AdaLN row
  `timestep_idx·3 + tag` with slot order shift/scale/gate (attn) then (mlp),
  `norm_out.linear` giving `shift, scale`, keyframe rows at `0.999·clean +
  0.001·noise` with the "last" anchor at `origin + span − 5/3`, `x0 = x + σ·v`.
- Weight keys are the Diffusers names, checked against the manifests in
  `h3_core::weights`. A missing key is an error, never a default. Check gate /
  weight presence with `has_linear`, never `contains("….weight")` (quantized
  and NVFP4 files store other names; `nvfp4_module` maps `ff.net.0.proj →
  ff.fc_in` etc.).
- Variants are presets in `h3_core::variant`; a checkpoint's
  `fastvideo_inference.json` overrides the preset. Base and Pika Ref2VA use
  `transformer_ref`. Adapters (Pika LoRA, Regen-2K LoRA, FastH3 V1 diffs,
  LongLive-Plug): dense deltas (`set_weight`, `diff`) merge in f32 at load,
  before quantization; LoRA pairs on the block and refiner linears stay an
  unmerged branch, `y = W x + B (A x)` (`linear::LowRank`,
  `Backend::linear_add`), because a merge keeps only what survives the
  device weight's rounding: LongLive-Plug's |ΔW|/|W| ≈ 2·10⁻⁴ kept a third
  in bf16 and a tenth in MXFP8, and its MXFP8 clips turned stylised
  (`docs/runs/2026-11-15-runpod-6000s-longlive-plug`). `H3_LORA_MERGE=1`
  merges as before; the branch costs ~0.6 s of a 7.0 s plug forward on the
  Server Edition, and Pika's FL2VA clip moves 28.6 dB with it (its delta
  survived the merge far better). `h3-plug4` is the base with LongLive-Plug's four-step
  adapter (convert `generator_lora.pt` with
  `scripts/reference/convert_longlive_plug.py`) on Pika's renoise rule over
  linspace(1, 0, 5) shifted 12 / 3, no CFG; a variant's missing adapter is
  an error: on the Server Edition with `--weights mxfp8 --decoder-weights
  mxfp8 --pv8` it makes a photographic clip in 34.7 s after load (4 × 7.0 s
  dense forwards, decode 6.1 s; V2's best 43.3 s), FL2VA 42.3 s.
  `pika-plug4` is LongLive-Plug's transfer to Pika Flex: Pika's task LoRA
  and the plug's stacked as one branch of rank 256 (the checker holds two
  stacked branches to their merge on the CPU and to the CPU on each
  backend), the plug's four forwards, Pika's buckets. On RunPod's Server
  Edition (fast recipe, 768p, fox assets; `docs/runs/2026-11-24-runpod-
  pika-plug4`, 183 / 183 checks): FL2VA denoise 33.6 s (4 × 8.3 s)
  against Pika's 49.4 s (6 × 8.2 s), Ref2VA 47.3 s against 69.8 s, peak
  41.9 / 43.9 GB; same scene and subject, a different sample (framing
  moves: 11–13 dB Y), clean. Run with real weights on the
  600 W Server Edition (`docs/runs/2026-11-08-vast-pro6000-server-variants`):
  base T2VA (49 × 10.7 s), FL2VA (49 × 12.7 s), Ref2VA (49 × 18.3 s: the
  reference image is 7176 Qwen3-VL tokens at the contract's 2048 short
  edge), Omni Ref2VA (8 × 14.1 s); on RunPod's Server Edition with the EU
  weights volume (`docs/runs/2026-11-12-runpod-pro6000-variants`): Pika
  Flex FL2VA (6 × 12.9 s) and Ref2VA (6 × 18.6 s), Regen-2K (3 × 99 s at
  2560×1440, base-VAE decode 30.7 s), all coherent; from the filled volume
  (`docs/runs/2026-11-12-runpod-pro6000-v2-omni-trim`) the V2 best recipe
  (stored MXFP8, MXFP8 decoder, `--vsa-qk8`, tables) gives denoise 37.9 s /
  decode 5.8 s / 44.3 s after load (load 129 s, prompt 190 s from the
  volume), Omni Ref2VA 8 × 14.1–14.4 s and Trim NVFP4 from the ComfyUI
  file 8 × 5.5 s (denoise 44.1 s, decode 8.2 s: NVFP4 is expanded per
  GEMM, no FP4 tensor-core path). Frames floor: 124
  (Pika 120). Pika Ref2VA needs `transformer_ref` beside the base
  components (`--model-dir` of symlinks when they live in two trees). Backends keep f32 tables and bf16
  activations apart: `copy` never mixes them (the vision tower's per-frame
  rope tables are uploaded, not copied). Renoise noise buffers span the
  conditioning rows (`flow_step` reads noise at the rows' offset).
  `h3 regen2k` decodes with the tree's `vae_fast/` decoder when it is there,
  as the release's pipeline does (`--released-vae` for the base VAE): 406.8
  s against 488.4 s, decode 9.4 against 30.7 s; peak 92.5 GB of 97.9, 80.5
  GB since the denoise state is freed before the decode
  (`docs/runs/2026-11-24-runpod-validate`, `…-runpod-roundA`).
- DWD UltraFrame (`crates/h3-dwd`, **AGPL-3.0-or-later**, kept out of
  every other crate; `h3 ultraframe` / `ultraframe-check` only with
  `--features dwd`, never a default feature or a release asset without the
  owner): pi-H3's DWD adapter over ComfyUI's single-file Ref2VA base
  (`DwdSource` overlay; Comfy-named LoRA pairs through
  `Adapter::open_comfy`; INT8 ConvRot blocks 46–49 dequantized at load),
  pi-Flow two-stage sampling with the LMS ×2 latent upscaler, and the DWD
  pixel head (Sol-H3 refiner on `FastDecoder::forward_rows`, fed from the
  DiT's last hidden rows through `Pipeline::denoise_with`'s hook: no video
  VAE). Held to the node pack (f3eab37) on tiny fixtures; no new ops, so
  every backend runs it; `ultraframe-check` passes on the CPU, lavapipe and
  CUDA. Real weights on an RTX PRO 6000 Server Edition (600 W, 595.112.07;
  `docs/runs/2026-12-15-runpod-pro6000-dwd`): fast mode, clean clips with
  audio at 960×1664 (32.3 s after load, 60.0 GB) and 2K (129.2 s, 83.5 GB).
  `H3_DWD_DUMP=DIR` writes the head's rows, stages and pixels, which
  fastvideo-rs's port is held to (1.6e-3).
- Fast VAE decoder (`fast_vae.rs`, `--fast-vae FILE|DIR` on `generate` /
  `regen2k` / `serve`, replacing the released decoder): the release's
  `vae_fast/fast_h3_vae_noncausal_24l.safetensors` (Sana
  `NonCausalViTDecoder`; not on the EU volume until a round fetches it).
  It decodes the whole clip in one pass: 24 layers, 5×16×16 windows
  shifted by 2 frames / half a window on odd layers (zero padding in front,
  never cyclic: a border window is a smaller box), 5 global rows per native
  5-latent block (they attend to their block plus themselves, a window to
  its tokens plus the global rows of the 1–2 blocks it overlaps), RoPE
  window-local. Windows are `Backend::box_rows` boxes: one launch gathers
  every equal-sized window of a time slab (`window_runs`) into `[window·
  heads, rows, d]`, one `attention` call runs them as heads, one scatter
  writes token-major. The file's `to_qkv` is per head `[q|k|v]` and `ff.w1`
  `[gate|up]`: the loader permutes both; a missed permute is 0.8 rel in the
  oracle test. Held to a literal host transcription of the padded / masked
  reference at 3e-7 (`matches_the_sana_transcription`); the checker has a
  tiny case (CUDA 1.3e-2, 188 / 188). `h3 vae-roundtrip` encodes a video and
  decodes the same latents with the released decoder and any of
  `--fast-vae`, `--vae-dir DIR` (another dense VAE), `--release-decoder
  FILE|DIR` (INT8 / NVFP4) and `--tae` (times, PSNR against the input and
  the released decoder, `--out-dir` y4ms). Server Edition
  (`docs/runs/2026-11-24-runpod-fast-vae`): 768p 3.1–3.3 s against the
  released decoder's 9.4 s (MXFP8 2.9 vs 6.6 s), 2K 11.3 s against 34.0 s;
  34.5 dB (768p) / 39.7 dB (2K) from the released decoder's output, no
  seams; a 768p draft's decode 8.65 → 2.71 s. `box_rows` moves 16 bytes
  per thread when the width allows (`fw_box_rows16`): 2K 1317 → 473 ms of
  gathers; with the chunk thread's crop and denormalise in one pass
  (`crop_t_denormalize`) the 2K decode is 10.7–10.9 s (was 11.85–12.08),
  6.86 s of it the forward, 1.58 s the heads and bf16 downloads
  (`H3_PROFILE=1` prints these host spans; `…-runpod-roundC`). The file is on the EU volume
  (`open-h3-regenerate-2k/vae_fast/`). Opt-in for `generate` / `serve`,
  the default for `regen2k`. WebGPU at 768p: 15.0 s against the released
  decoder's 52.9 s for 68 frames; the token-row buffers bind whole, so
  sizes over the backend's binding (2K on NVIDIA) are refused up front.
- LightX2V's MiniMax-H3 Turbo LoRAs (`h3-turbo4` / `-ref`, `h3-turbo8` /
  `-ref`, `lightx2v/Minimax-h3-Turbo`) and LongLive-Plug's CFG LoRA
  (`h3-cfg`, not combined with the few-step one, as its card advises) are
  presets over the base DiT with LightX2V's recipes (Euler on
  linspace(1, 0, n + 1), shifts 6 / 3 for 4-step v1.0, 12 / 3 otherwise).
  An adapter's pair scale follows LightX2V: a per-layer `<module>.alpha`
  tensor, else the file's `alpha` metadata, both over the pair's own rank,
  else the config's alpha / rank; times `--adapter-strength`. Turbo 8 v1.2
  also carries rank-16 pairs on every `adaln_proj.linear` and on
  `norm_out.linear`: the AdaLN tables run them as a branch, and a `--tables`
  file computed for another variant is refused when an adapter touches the
  modulation.
- LongLive-H3 (`--variant longlive-h3`, aliases `longlive` / `llh3`;
  `Andyson/LongLive-H3`, a merged Diffusers `transformer/` with the base
  manifest's 638 keys, any other tensor an error; text encoder, tokenizer
  and VAEs from h3-base via `--model-dir`, the tree via `--variant-dir`):
  `Sampler::Chunked { nfe }`, 8 chunks (video edges `0, 5, …, 35, 37`,
  audio `ceil(i·85/3)` then 207) × 3 evaluations (`--steps 3 | 4`),
  sigmas shifted 12 / 3, x0-prediction with fresh noise per stage, CFG 1,
  T2VA at 124 frames only, dense attention only (VSA refused). Chunk `c`
  attends to text, chunk 0, `c − 2`, `c − 1`, itself; text to text; so the
  K/V cache (`H3Dit::forward_pass`, `KvCache`: slots text, chunk 0, ring
  `2 + c mod 2`, every layer gathers before it writes) is the release's
  recompute-everything forward exactly, not an approximation. Context
  chunks run once at clock 0.999 on `0.999·clean + 0.001·noise`. Noise is
  h3's `Rng` in the release's draw order (no seed parity with torch).
  Held to the release's own sampler (`make_longlive_h3_fixture.py`,
  torch 2.15.0+cpu / diffusers 0.43.0, `parity_longlive_h3.rs`: all 24
  evaluations and the final latents ~3e-7); `h3 check` has dense,
  streamed == resident, qk8 and pv8 chunked cases. K/V cache ~21 GiB bf16
  at 768p (`h3 plan`). RTX PRO 6000 Server Edition (600 W, 595.112.07;
  `docs/runs/2026-12-08-runpod-pro6000-longlive-h3`): 204 / 204 CUDA
  checks; bf16 denoise 28.4 s + decode 8.9 s at 66 GB peak, `--weights
  mxfp8 --pv8 --fast-vae` 20.1 + 2.5 s (23.0 s after the prompt, 50 GB),
  `--stream-blocks` 31.3 s at 31 GB and byte-identical to resident;
  every recipe clean with audio, the 8-bit ones other samples (14–18 dB).
- LongLive-H3 memory pictures (Agentic LongLive's `longlive_h3` worker,
  NVlabs/LongLive 9fc80b2 `core.py` / `worker.py`, read, never imported):
  the chunked sampler takes images as `Reference::Image` with
  `Request.memory` (`MemoryRequest { ref_seconds, video_start_seconds,
  keep }`), so `longlive-h3` lists `Task::Ref2va` on the one transformer
  (no `transformer_ref`, no vision tower). Each picture is cover-resized
  (bicubic) and centre-cropped to the canvas, VAE-encoded as a keyframe
  with its own `Rng` seed (`PICTURE_VAE_SEED` 20261020; the release draws
  the posterior through torch's generator, so no seed parity there) into
  one latent frame; after the text pass one memory pass writes
  `KvCache` slot 1 (`[text | memory | chunk 0 | ring]`, `slot_caps`,
  `cache_bytes(cfg, g, text, memory, bytes)`, `h3 plan` prints the cost
  per picture): rows `patchify(0.999·lat + 0.001·eps)` with `eps` from
  `Noise::memory_draw` (`Rng::new(MEMORY_NOISE_SEED = 20261019)` on the
  seeded path, the next draw in order under `Replay`), clock 0.999, the
  video tag, positions `text + offset_j` on frame 0's spatial grid
  (`ChunkGeometry::positions_with(shift, offsets)`; `positions` is the
  old call), reading text only; every chunk then reads text, memory and
  its retained chunks. The video's and audio's times move by `shift`.
  Layouts (`h3_core::chunked::memory_layout`, the worker's rules and
  errors, 40 ticks per second): **sink** `offsets = 40·ref_seconds`
  (non-decreasing, one per picture, the last below `shift =
  40·video_start_seconds`), **ref2va** (pictures, no times: offsets
  `0, 1, …`, shift `n`), **shift** (no pictures, `video_start_seconds >
  0`), **t2va**. Keep masks (`token_keep`, `memory_keep`; CLI
  `mask_keep`): the mask as PIL `L` (`Image::to_gray`), bilinear
  cover-resize + centre crop to the canvas (`cover_canvas`), a token kept
  when its 32×32 cell's mean ≥ 0.1; a picture without a mask, or whose
  mask keeps nothing, keeps every token; all pictures dropped is an
  error. Any `17k + 5 ≥ 124` frames (`shot_frames`); keyframes, a
  continuation, video / audio references and VSA are refused; the memory
  fields on another sampler are an error. Held to the worker's own
  `core.py` run (`make_longlive_h3_memory_fixture.py`: two pictures,
  sink offsets `[0, 10]`, shift 80, a keep mask dropping 2 of 12 rows;
  `parity_longlive_h3_memory.rs`: every evaluation and the final latents
  ≤ 5e-7, and without the mask or the shift 3.5e-3 off); `h3 check` has
  `chunked sampler tiny memory pictures (sink layout, keep mask)` (CPU and
  lavapipe; not yet run on CUDA / real weights). CLI: `h3 generate --ref
  IMG… --ref-seconds 0,0.25 --video-start-seconds 2 [--ref-mask FILE|-]…`;
  `h3 serve` takes `ref_seconds: [s]`, `video_start_seconds: s`,
  `ref_masks: [null | {b64, mime}]` (400 with the layout error), reports
  the layout in the job's `memory_layout`, `/api/info` `memory` (`sink`,
  `ticks_per_second`, `shot_frames`, the defaults `[0, 0.25, 0.5]` / 2.0,
  `token_cell`, `max_pictures`; `null` elsewhere), `running` (the job
  being made) and `variant` / `width` / `height` / `frames` defaults, the
  synthetic engine included; `--synthetic --variant longlive-h3` runs the
  tiny chunked sampler (`synthetic_longlive_engine_takes_memory_pictures`),
  and a chunked engine computes its AdaLN tables once at start when no
  `--tables` is given (fixed clocks). FastH3-Omni's sink layout is not
  ported.
- Draft tier: `--variant draft` is `h3-plug4` (LongLive-Plug's 4-step
  distillation), `--tier 480p | 768p` sets any variant's canvas (832×480 /
  1344×768 at 16:9). A draft is refined with `h3 regen2k --draft`, which
  keeps its composition; a 480p draft is a different sample from the 768p
  one for the same seed, so never re-render a picked draft at another
  tier. On the 600 W Server Edition with `--tables` and the fast recipe: a
  480p draft in 8.6 s after load (TAEH3), 768p 30–35 s, Regen-2K 446 s
  (`docs/runs/2026-11-17-vast-pro6000-turbo-cfg-draft`). The least VRAM
  of any H3 path: a draft from `--embeds` (no text encoder) with
  `--stream-blocks` peaks at **7.5 GB at 288p, 10.6 GB at 480p** (resident
  28.8 / 31.4 GB) at the same speed (480p denoise 7.8 vs 7.6 s;
  `docs/runs/2026-11-24-runpod-pika-plug4`), byte-identical to resident with
  the cuBLASLt candidate pinned (unpinned, a streaming run can time and pick
  other candidates: 13.6 dB once; `docs/runs/2026-11-24-runpod-validate`). With `--weights int4
  --stream-blocks --ffn-chunk 4096` (CUDA) **8.9 GB at 288p, 10.1 GB at
  480p** (int4 resident 23.9 GB at 2.9 s per step, a clean other sample),
  at resident speed (480p 2.89 vs 2.87 s per step, byte-identical; 288p
  0.94 s, 5.8 s after load) since streamed int4 stays packed and
  page-locked on the host (`Q4Packed`, `weight_q4_packed`; packing per
  upload made it 11 s; `docs/runs/2026-11-24-runpod-roundA`, `…-roundC`).
  WebGPU ran a whole step ahead of the GPU, so no dropped buffer was freed
  until a download; it now waits once more than `H3_WGPU_INFLIGHT` (4)
  submissions are outstanding: 480p int4 streamed 54.5 → 16.5 GB, resident
  plateau 39.4 → 27.4 GB, same speed (55 s per step) and bytes. The
  transient right after load (47.3 GB resident, 16.2 GB at 288p streamed)
  was wgpu's upload staging: each `create_buffer_init` / `write` keeps a
  staging copy until a submission carrying it completes, and `generate
  --tables` submitted nothing before its first step, so every weight was
  held twice. Uploads now submit the pending writes every 256 MB
  (`H3_WGPU_STAGE_FLUSH_MB`, 0 = never): 6 GB of uploads held 12.3 GB
  without it, 6.4 GB with it, on an RTX PRO 6000 WS
  (`docs/runs/2026-11-25-vast-pro6000ws-f16-staging`, the ignored
  `wgpu_upload_staging_probe`; lavapipe shows nothing either way); a real
  480p int4 `generate` peaks at 27.3 GB instead of 47.3 GB, byte-identical,
  and 288p streamed at 11.3 GB instead of 16.2 GB
  (`docs/runs/2026-11-25-runpod-coldstart-staging`). Without
  `--tables` every run spends ~46 s on the AdaLN tables.
- `--tier 288p` is H3's 480×288 (288×480 at 9:16, 288×288 at 1:1:
  `canvas_size` with short edge 288 and a 480×288 budget), on the 32-pixel
  grid like every tier; it replaced a 272p tier (480×272 cropped from
  480×288) on 2026-11-18. A `--width` / `--height` off the grid still
  renders the canvas rounded up to 32 and `generate` / `serve` centre-crop
  the decoded frames (`finish.rs`). `--upscale realesr-animevideov3.safetensors` runs Real-ESRGAN
  ×4 (`esrgan.rs`, fastwan-rs's network: convs with
  `ConvEpilogue::Prelu` on all three backends, `pixel_shuffle`, the 8-bit
  residual on the host; byte-identical to fastwan-rs's on the real
  weights) at any size, `--upscale-factor 2 | 3` Lanczos-resampling the ×4
  frames (default 4 up to 480p, 2 above). Regen-2K follows the draft's
  aspect (`regen_canvases`: snapped to a standard family within 3 %, the
  768p draft canvas and a 1440-short-edge output; 2560×1440 / 1440×2560).
  AdaLN tables record their transformer (`h3.transformer`): Ref2VA's
  `transformer_ref` has its own modulation, and a table from the other DiT
  is refused. Server Edition, fast recipe, `--tables`
  (`docs/runs/2026-11-17-vast-pro6000-ref2va-upscale`, 180 / 180 checks):
  a 480×288 draft 4.0 s (measured as 272p, the same canvas cropped) + ×4
  upscale 1.7 s (TAEH3: 2.8 s), 480p
  10.6 + 4.4 s to 3328×1920, 768p 34.7 + 18.5 s to 2688×1536 (×2: the
  host Lanczos of the ×4 frames is most of it). 288p is below H3's
  trained tiers: the landscape fox ghosted at that canvas (twice, also
  through `serve` on RunPod), the portrait did not; 480p is the smallest
  reliably clean tier. Ref2VA: draft 480p 19.4 s denoise
  (4.8 s per forward, 2.5× T2VA's), `h3-turbo4-ref` 46.4 s, `-turbo8-ref`
  92.7 s at 768p, all keeping the reference's subject.
  Regen-2K from 272p (480×288-canvas) drafts: 9:16 → 1440×2560 in 446.5 s, 16:9 →
  2560×1440 in 450.1 s (the 2K canvas sets the cost, whatever the draft).
- AdaLN: the 13 B modulation weights are never resident. Tables are computed
  per generation by streaming each block's weight through the backend once,
  or loaded from an `h3 adaln-tables` file; `h3 quantize --skip-adaln` then
  writes a DiT without them. A file stores F16 rows unless `--f32`: F16
  rounds them, and the run is then another sample of the scene, not the
  run that computes its own (288p, Server Edition: h3-plug4 21.0 dB,
  h3-turbo8 24.7, fasth3-qad-v2 22.7; F16 files agree with each other
  byte for byte). An F32 file is the run itself: each timestep's row is its
  own one-row GEMM (`H3Dit::adaln_tables`; one GEMM over the batch let cuBLAS
  pick its kernel by the row count, and fasth3-qad-v2 came out 22.1 dB from
  its own-table run), and `check` holds a subset's rows equal to the full
  batch's, plain and with a LoRA on the modulation (263 / 263 on CUDA). With
  the candidate pinned (`H3_CUDA_LT_NTH=0`), h3-plug4, h3-turbo8 and
  fasth3-qad-v2 at 288p seed 7 were byte-identical, video and audio, with
  and without `--tables` of their F32 file
  (`docs/runs/2026-12-14-runpod-pro6000-adaln-f32`). `adaln-tables … --check` validates a file for a preset
  without reading weights. Precomputed for every preset but `regen-2k`
  (which computes its own with the Sharp curve branches) and each task's
  transformer (`<preset>[-ref]`, plus `h3-25step`), 24 files each way, with
  `sha256.txt`, in R2 `fv-weights/weights/h3-rs/tables/<folder>/` and the
  same folder on the EU volume under `/workspace/weights/h3-rs/tables/`: F32
  (use these) in `20261214-h3-1e859f1-f32/` (11.96 GB, read back and hashed;
  `docs/runs/2026-12-14-runpod-pro6000-adaln-f32`), F16 in
  `20261214-h3-859226c/` (5.84 GB;
  `docs/runs/2026-12-14-runpod-pro6000-adaln-tables`). The F16 set
  equals the earlier base / 25-step / Pika / plug4 tables and R2's
  `20261210-h3-0.2.0` Omni and LongLive-H3 ones in payload. A table
  costs 160–215 s on the base DiT whatever its timestep count (one-row
  GEMMs: 195–235 s three at a time; a pod's 94 GB memory limit kills eight
  at once).
- VSA-H3 (`h3_core::vsa`): dense prefix tiles never straddle segments;
  per-region top-k with ties to the lower index; the gate branch is
  `softmax(all tiles) · V̄ · gate`; reference videos are regions at keep rate
  0.1 (Omni), continuation clips stay dense. The CPU oracle is
  `h3_cpu::vsa_reference`. A plan that keeps every tile (`TilePlan::
  is_dense`: dense layers, the dense first steps of a run) means dense
  attention over the natural order, with the dense 8-bit recipes when
  the spec asks, plus `pooled[tile(tok)] · gate`; every backend runs its
  dense kernel there (CUDA `fw_vsa_gate_add`, WebGPU elementwise op 20),
  the all-tiles fine stage having cost ~2× for the same softmax
  (`docs/runs/2026-11-14-vast-5090-dense-steps`).
- Parity with PyTorch: `scripts/reference/make_fixtures.py` (run on CPU
  against FastVideo b4faeae / transformers 5.23.0 / torch 2.12.0+cpu on
  2026-11-14; the recipe is in its docstring) writes the committed tiny
  fixtures, and `cargo test -p h3-model --test parity`, `-p h3-text --test
  parity` hold the DiT, both VAEs (encode and decode) and the Qwen3-VL
  conditioner (every layer up to its output, DeepStack included) within
  2e-3 of the reference. The tiny configs are pinned to the fixtures
  (audio VAE `latent_dim` 24 = 4 × 6 channels, Qwen3-VL vision patch 16,
  DeepStack indexes [0, 1], image / video / vision-start / end ids 62 /
  63 / 60 / 61); a tiny-config change means regenerating. Regenerate only
  when a reference library changes, and record the version. At full width
  `scripts/reference/full_parity.py` runs FastVideo's DiT on the real
  checkpoint's first N blocks (embedders, refiner, head; CUDA torch on the
  GPU: FastVideo picks NCCL whenever NVML sees one) and `h3 parity-dit`
  compares: h3-base's first 8 blocks against FastVideo a7eb340 (CUDA torch,
  f32): the CPU 8.2e-7 / 1.1e-6 (video / audio), CUDA 5.4e-3 / 5.0e-3, 2
  blocks 3.5e-3 / 4.3e-3 (`docs/runs/2026-11-24-runpod-roundA`); `--tiny`
  checks the pair locally.
- WebGPU step profile (`docs/runs/2026-11-24-vast-pro6000ws-wgpu-profile`,
  RTX PRO 6000 Workstation Edition, 615.71.09, `bench` synthetic weights,
  480p int4 draft): 56–58 s per forward against CUDA's 3.8 s; `flash` 37.5 %
  (428 vs 27 ms per call), the `linear3_q4` GEMMs 62 % (FFN up 282 vs 17.7
  ms), elementwise + head_split + norms 0.5 %: 16-bit activation storage
  would save memory, not time. fastwan-rs's `linear4` (128×128 tiles, 8×8
  per thread, bit-identical to `linear3`; GEMMs of ≥ 128 rows) and `flash3`
  (vec4 panels, four threads per softmax row, with h3's GQA / causal / VSA
  sub-chunks / gate / pv8 / empty-chunk skip) are the defaults since
  2026-11-24: 480p int4 53.1 → **29.3 s** per forward, 288p 15.3 → 8.5 s,
  480p native 28.2 s, same memory; flash 403 → 233 ms, FFN up 265 → 140 ms
  (33 TFLOP/s) on a Vast RTX PRO 6000 WS, 615.78.08
  (`docs/runs/2026-11-24-vast-pro6000ws-linear4-flash3`; 197 / 197 there).
  `H3_WGPU_LINEAR=3` / `H3_WGPU_FLASH=1` select the old kernels (their own
  conformance pass). `flash3h` (fastwan-rs's f16-math attention with the
  same h3 extensions; `H3_WGPU_F16=attn`, or `=1` with the f16 GEMM; pv8
  calls keep `flash3`: E4M3 V codes times P overflow an f16 partial sum) is
  3 % slower than `flash3` on that NVIDIA card natively (211 vs 205 ms per
  480p call), so it stays opt-in, for AMD / Apple. The f16 GEMM is the
  64×64 `linear3h` and replaces only `linear3`: in place of `linear4` it
  made a 480p native forward 24.5 → 41.5 s (`docs/runs/2026-11-25-vast-
  pro6000ws-f16-staging`); `linear4h` is not ported, and no f16 path
  reaches the int4 GEMMs.
- WGSL rules (from fastwan-rs): named vec4 accumulators, never arrays indexed
  in loops; zero loop-local accumulators explicitly; every declared binding
  statically used. A rounding recipe that must match the oracle divides with
  a correctly rounded division (`div_rn` in `nv_act.wgsl`, CUDA
  `__fdiv_rn`), never `/` (2.5 ulp allowed; NVIDIA divides through a
  reciprocal, which failed two W4A4 checks at 1.2–3.2e-2 on an RTX PRO 6000;
  lavapipe reproduces it with `a * (1 / b)`), and builds powers of two by
  bitcast, not `exp2`. Kernels and their CUDA twins share names (`fw_<op>`).
- `h3 serve` binds 127.0.0.1, answers CORS for one `--allow-origin` only, and
  rejects non-JSON or foreign-origin generate requests; `web/demo.html` is
  compiled into the binary (rebuild after editing).
  Its sampler is fixed, so without `--tables` it computes the AdaLN tables
  once at start from the plan's clean times (`pipeline::plan_timesteps`: the
  ladder's steps, the keyframe clock and 1; a chunked sampler's clocks) and
  every job, whatever its task, reuses them (`/api/info` `tables`: `file` |
  `engine` | `job`). Each job computed its own before, ~46 s on the real
  model, which every job of a variant without a table file paid (`h3-turbo4`
  / `-turbo8` / `h3-cfg`: fastvideo-studio's segments on them took ~64 s
  against `h3-plug4`'s 16.5 s, `docs/runs/2026-12-12-runpod-6000s-modes`
  there). Over 2 GiB of rows (a base model at ~100 timesteps), or with
  `H3_SERVE_TABLES=job`, jobs compute their own as before. The tiny pipeline
  gives the same bytes either way, with and without keyframes
  (`tables_of_the_plan_serve_every_task`); not yet timed on a GPU.
  `--tables-cache FILE` keeps the engine's tables between starts: a file that
  fits (same variant, transformer, `h3.recipe` = task / variant dir / adapters
  / strength / steps, a row for every plan timestep) stands in for `--tables`
  before the load, so the modulation weights are not read (`tables: cache`);
  otherwise the engine computes, writes the file (`.partial`, renamed) and
  runs on the file's f16 rows from that first start on, so a clip does not
  depend on which start made it. The caller owns the file's place (one per
  recipe); on the synthetic engine
  `the_tables_cache_is_written_once_and_read_back_by_the_same_recipe`.
  `serve` crops off-grid sizes like `generate` (`finish.rs` is shared) and,
  with `--upscale`, runs Real-ESRGAN on a finished clip when the request
  asks (`upscale: true | 2 | 3 | 4`): stage `upscaling`, frames kept as
  JPEGs (`/api/jobs/<id>/hd?frame=N`; raw ×4 frames of a 480p clip would be
  2.4 GB per job), the page decoding a 16-frame window of ImageBitmaps
  around the playhead. Its default factor (`finish::serve_factor`) is the
  largest whose output fits 2560×1440; `generate`'s is ×4 up to 480p.
  Checked on the synthetic engine in Chromium (CPU backend); on the Server
  Edition (`docs/runs/2026-11-24-runpod-validate`) a 480p draft's ×2 / ×4
  upscale takes 5.1–5.4 / 4.8–5.2 s and 768p auto (×2) 17.5–19.3 s,
  JPEGs included. One request carries a task's inputs (no per-job `h3 generate`
  for a hosted worker): `task` (`t2va | fl2va | ref2va`, default inferred
  from the media, else t2va / the start task), `first_image` / `last_image`
  `{b64, mime: image/png | image/jpeg}`, `refs` `[{kind: image | video |
  audio, b64, mime?, audio_b64?}]` (video = Y4M, audio = WAV, a reference
  video ≥ 22 frames), `continue` `{b64: y4m, audio_b64?}`; decoded on the
  HTTP thread (400 with the reason; WAVs resampled to the resident audio
  VAE's rate, 32 kHz, the tiny model's 320 Hz: at 32 kHz a 0.3 s clip was
  ~1900 reference rows and 22 s per tiny step), sized and VAE /
  vision-encoded on the engine thread (`inputs.rs` is shared with
  `generate`, which now refuses a reference video under 22 frames instead
  of panicking in `trim_reference_frames`'s slice). Body cap 64 MiB
  with a media field, 64 KiB without, 413 above. `/api/info` has `tasks`
  (what the resident DiT takes: `--task ref2va` loads `transformer_ref` so
  that engine serves Ref2VA only; Pika's per-task adapter pins the start
  task; a gallery engine without `--encoder` has no vision tower, T2VA
  only, and with one it serves FL2VA / Ref2VA too; the synthetic
  engine all three on the tiny pipeline) and `inputs.max_body_bytes`; a
  job's status has `task` and `ref_count`; the page sends a First / Last
  frame pair when `tasks` lists fl2va. The encoders load only for the
  served tasks. `cargo test -p h3-cli` runs an FL2VA and a Ref2VA job
  through the synthetic CPU engine over HTTP.
- CUDA kernels load as SASS: NVRTC compiles `kernels.cu` for the device's
  own SM (`sass_arch`, `compile_cubin`, `nvrtcGetCUBIN`) and PTX for
  `compute_XY` only when NVRTC has no real target or the cubin failed,
  fastvideo-rs's `nvrtc_sass` rule: a cubin needs no PTX JIT, and NVRTC 13.4
  against driver R595 rejected PTX with CUDA_ERROR_UNSUPPORTED_PTX_VERSION
  (fastvideo-studio's first CUDA 13 image). `cargo test -p h3-cuda` compiles
  cubins for sm_89 / sm_120 with libnvrtc alone.
- Backends: `--backend cuda | wgpu | cpu` never falls back (the chosen
  one works or the run stops with its error); `--backend auto` (the
  default) takes the first that works of CUDA (if built in), WebGPU (if
  built in), the CPU. `Cuda::new` returns an error when libcuda is missing
  (cudarc itself panics), which is what lets `auto` move on in a container
  started without the NVIDIA runtime.
- Container (`Dockerfile`, `.github/workflows/container.yml` →
  `ghcr.io/zaitrarrio/h3-rs:{sha-…,branch,latest}`): `h3` built with
  `--no-default-features --features cuda` on debian:bookworm-slim plus only
  libcublas / libcublasLt / libnvrtc 12.8 (675 MB compressed, cuBLASLt is
  most of it); the driver comes from the host (R570+ for CUDA 12.8).
  Entrypoint `h3`: `serve --addr 0.0.0.0:7860 …` as a service, any
  subcommand as a CLI, `worker` on RunPod serverless. CI smoke-tests it on
  the GPU-less runner (CPU op checks, `auto` on a host with no
  driver, a worker job, the synthetic service over a
  mapped port) before pushing. A local `docker build` inside the agent
  sandbox needs its proxy CA in the build stages (a scratch copy of the
  Dockerfile; never commit that).
  Validated on RunPod (`docs/runs/2026-11-18-runpod-container`, image
  `sha-3030e53`, public): `serve` on an RTX PRO 6000 pod (ready 255 s
  after create, a 480p draft through the proxy URL and from the hosted
  page) and `worker` on a serverless endpoint that got an RTX 4090
  (`check --backend cuda` 180 / 180, a streamed 480p `generate` uploaded
  to R2). A pod's start command is the image's CMD (after the `h3`
  entrypoint). Serverless `BLACKWELL_96` stayed throttled; pools are a
  comma list tried in order (`BLACKWELL_96,ADA_24`). Cold starts are the
  volume reads (load ~5 min, prompt ~5 min on serverless).
- Text encoder (`h3_text::Placement`, `crates/h3-cli/src/encoder.rs`):
  `--encoder auto | stream | host | resident | none` × `--encoder-weights
  bf16 | int8 | int4 | nvfp4` (int8: Q8 weight-only on the 50 language layers,
  45.4 → 23.4 GB; `h3 quantize-encoder` writes `text_encoder_int8/`, picked
  up by default; int4 = the DiT's HQQ g32 `Q4`, kept `Q4Packed`, 17.0 GB;
  `h3 quantize-encoder --encoder-weights int4` writes `text_encoder_int4/`
  (15.2 GB on disk, 25.1 for int8), read straight into `Q4Packed`; nvfp4: FastVideo's serialized Qwen3-VL, QAD-v2's
  `text_encoder/` = R2 `fasth3-text-encoder-nvfp4/a0dc05a…/`, read from
  `--encoder-nvfp4 DIR` or `<model-dir>/text_encoder_nvfp4`, 16.5 GB;
  `weight_packed` low nibble first, 128×4-swizzled `weight_scale`,
  `weight_global_scale`; W4A4 at a unit activation scale like the release's
  `MiniMaxH3SerializedNVFP4LinearMethod`; re-quantizing the bf16 rows
  gives its codes and scales byte for byte). Server Edition, fox prompt
  (`docs/runs/2026-12-14-runpod-pro6000-encoders`): bf16 / int8 / nvfp4
  resident 47.2 / 24.7 / 13.8 GB peak, opened in 9.5 / 5.2 / 14.6 s,
  streamed 8.8 / 4.4 / 13.8 s; against bf16 int8 rel 2.9e-3, nvfp4 rel
  0.17 at cosine 0.9997 (the norms move); QAD-v2 clips 16.3 / 15.1 dB Y
  from the bf16-encoder clip, the same scene, clean.
  Non-resident layers are read on a thread one layer ahead and uploaded on the
  side queue (`prefetch_*`). Reads go through `SafetensorsDir::read_into`
  (parallel `pread` into the final buffer), never the mmap: page faults made
  bf16 streaming 37 s per prompt against 6.5 s. Every placement gives the
  same bits per format; int8 against bf16 is ≤ 8e-3 relative, clips within the
  first-call cuBLASLt rounding band (14 dB). `auto` = resident if device free
  ≥ need + `H3_ENCODER_RESERVE_GB` (16), else host if `MemAvailable` ≥ need +
  16 GB, else stream; stream for one-prompt runs; `serve` opens the encoder
  last so free memory is real. `--prompt-cache` keys on prompt + tokenizer +
  encoder file headers + output layer + format (f32 rows, 32 in memory).
  `serve`: gallery, then cache, then encoder (`prompt_source` per job); a
  gallery without an encoder is gallery-only. Server Edition: bf16 resident
  opens in 35 s, ~0.1 s per prompt; int8 tree resident 7 s / 0.1–0.2 s
  (`docs/runs/2026-11-18-runpod-text-encoder`). RTX 4090 (24 GB, 450 W,
  595.112.07, PCIe 4 ×16; `docs/runs/2026-12-14-runpod-4090-int4`): int8
  resident OOMs, **int4 resident fits (18.5 GB peak, opens in 17 s, 0.2 s
  per prompt)**, int4 host 0.8 s / 21 GB RAM, int8 host 1.0 s / 25 GB, bf16
  host 1.9 s / 46 GB, streamed bf16 / int8 / int4 17 / 9.5 / 16 s per
  prompt; embeddings 3.1e-2 relative from bf16 for int4 (int8 3.5e-3), and
  an h3-plug4 clip from int4 embeddings is the same scene, clean, 15.3 dB Y
  from the bf16-embedding clip (int8 16.0 dB). HQQ at load (no tree) 289 s.
- int4 recommendation (measured on that RTX 4090 only, h3-plug4 480p and the
  encoder; 768p not measured): use the **int4 text encoder** on cards of
  ≤ 24 GB that must keep it resident (int8 does not fit; host RAM ≥ 25 GB
  makes int8 host the closer choice at 1.0 s per prompt). For the DiT,
  streamed blocks cost nothing at 480p on a 4090 (bf16 / int8 / int4 all
  6.3–6.5 s per step at 10.1–10.7 GB), so keep **bf16 streamed** where the
  host holds ~88 GB; int4 moves the sample furthest (9.4 dB Y from bf16,
  int8 15.6 dB, all clean) and pays only for a resident DiT (23.2 GB, same
  speed, byte-identical to streamed) or a host without that RAM.
- `h3 worker` (`worker.rs`) speaks RunPod's serverless protocol itself
  (runpod-python's `rp_job` / `rp_http` / `rp_ping`: job-take with
  `job_in_progress`, job-done with `isStream=false`, pings with `job_id`,
  `Authorization: $RUNPOD_AI_API_KEY`), so the image has no Python. A job
  is `{"args": [...], "uploads": {"name": "PUT URL"}, "timeout_s"}`: `h3
  <args>` runs in a fresh per-job directory, uploads only name files inside
  it (no absolute paths or `..`), and the output carries the exit code,
  time, stdout / stderr tails and the files left. `serve` / `worker` are
  refused as jobs. `--test-input job.json` runs one job locally.
  A job's `"stage": [paths]` copies files / directories under
  `H3_STAGE_FROM` (`/runpod-volume`) to `H3_STAGE_TO` (`/stage`) before
  the run (8 parallel copies, files already there at the same size
  skipped, so a warm worker copies nothing; paths outside the root
  refused); `args` name the copies. The volume pages into an mmap at
  ~0.2 GB/s but copies at ~3 GB/s in parallel: the cold draft job went 626
  → 162 s (147 GB staged in 48 s, load 74.9 s, prompt 12.9 s), a warm
  worker 100 s, the same job from the warm-cached volume 397 s
  (`docs/runs/2026-11-25-runpod-coldstart-staging`, a pod running `worker
  --test-input`; the serverless disk's copy rate is not measured).
  `scripts/runpod/container.py` starts the image on a pod (service) or a
  serverless endpoint (CLI) through RunPod's GraphQL API (rest.runpod.io
  is unreachable from the agent sandbox). RunPod resource tags are
  dashboard-only and for organization accounts; the scripts name every
  resource `h3-rs-…` instead.
- Site: https://h3-video.gialabs.sh (also https://h3-rs.pages.dev; classic
  Cloudflare Pages project `h3-rs`, a proxied CNAME in the `gialabs.sh`
  zone), built by `web/build.py` into `web/site/` and deployed with
  `scripts/deploy-pages.sh`. The project was created with wrangler's
  `--force` (classic Pages, not Workers); later deploys need no flag.
- Diagnostic switches (`H3_PROFILE`, `H3_STALL`, `H3_TRACE`,
  `H3_STREAM_STRESS`, `H3_CUDA_LT_NTH`, …) must leave a clip's bytes alone
  apart from a pinned candidate: the plain-FP8 timing probe (first call per
  shape under `H3_PROFILE` / `H3_STALL`) wrote its unscaled output into the
  model and every diagnostic clip of a Server Edition round was garbage
  while the checker passed (`docs/runs/2026-11-14-runpod-6000s-probe-bug`).
  A GPU round runs `h3 check --backend cuda` plain and under each switch,
  and a clip with and without the switch must be byte-identical.
- Tests: `cargo test --workspace` (the WebGPU suite needs a Vulkan driver:
  `mesa-vulkan-drivers`, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`,
  `H3_ALLOW_SOFTWARE=1`); the CUDA compile test needs libnvrtc on
  `LD_LIBRARY_PATH` (`pip install nvidia-cuda-nvrtc-cu12`).
- The tiny configs (`*Config::tiny*`) form one pipeline: `h3 serve --synthetic`
  and the checker run them end to end, and `config::tests::tiny_models_agree`
  pins their channel counts to each other. Change them together.
- Releases: semantic-release (`.releaserc.json`, tooling pinned in
  `package.json`) runs on every push to `main` (`release.yml`). Conventional
  Commits decide the version (`feat` minor, `fix` / `perf` / `revert` patch,
  `!` or a `BREAKING CHANGE:` footer minor while the major is 0, everything
  else releases nothing); the repo squash-merges, so the **PR title** is the
  commit and the `pr-title` check enforces the form. It tags `vX.Y.Z` and
  writes the notes into a draft GitHub release; the binaries are then built
  from the tag with the version stamped into the checkout
  (`scripts/release/stamp-version.sh`: Cargo.toml / Cargo.lock in git stay at
  0.1.0, nothing is pushed back to `main`, `h3 --version` is the tag)
  and attached, and the draft is published only when every asset is there.
  Assets: `h3-<version>-x86_64-linux-cuda12.tar.gz` (CUDA 12.8 + WebGPU + CPU, built on ubuntu-22.04 for its glibc) and `…-cuda13.tar.gz` (CUDA 13 + WebGPU + CPU); no macOS / AMD build until `h3 check` has passed there, each with a `.sha256`. The container image is not versioned by it: a tag pushed with the workflow token does not trigger `container.yml`. A failed build job is
  re-run from the Actions tab; a new push would release the next version and
  strand the draft. A repo with no `vX.Y.Z` tag makes the workflow stop
  rather than release 1.0.0: tag the current version once. Untested until
  the first release runs; the first one is the test.

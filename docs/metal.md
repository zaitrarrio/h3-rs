# Metal backend (`h3-metal`)

Native Apple Metal implementation of the `h3_core::Backend` trait, for
Apple Silicon Macs. WGSL shaders were ported to MSL one-for-one from
`crates/h3-wgpu/src/shaders/*.wgsl`; the Rust dispatch mirrors
`crates/h3-wgpu/src/lib.rs`. The CPU backend remains the reference — GPU
code is trusted only after `h3 check --backend metal` passes on a Mac.

```bash
cargo build --release --features metal      # macOS
./target/release/h3 check --backend metal   # tolerance 1e-2 (f16 weights)
```

On Linux the crate builds as a stub: `Metal::new()` errors with "Metal
requires macOS (Apple Silicon)", so the workspace still `cargo check`s and
the CLI reports a clear message instead of failing to build.

## Design

- **Activations f32**, exactly as on CPU/WebGPU. **Weights f16 pairs**
  packed in `u32` words (iff all |v| ≤ 65000 and cols even), otherwise f32.
  Q8 (4 codes/word) and Q4 (8 codes/word, interleaved [scale, zero] f16
  pairs) are dequantized **in-kernel**; NVFP4 / MXFP8 weights are stored
  dequantized, with `linear` rounding the activations through NVFP4 /
  MXFP8 first, exactly like the CPU reference.
- **Params as `constant uint *p` word arrays** (floats as bits) — no
  Rust/MSL struct-layout agreement needed. `set_bytes(0, 128, ...)` with
  32-word arrays; buffers at indices 1+.
- **Buffers `StorageModeShared`**; downloads are sync + memcpy.
  `alloc` is zero-filled on the host (Metal does not zero-fill).
  `write` flushes + waits, then host memcpy. `copy` via a blit encoder
  (temp alloc for same-buffer copies).
- **Dispatch**: one command encoder, submitted in batches of 64
  (`H3_METAL_BATCH=n`; `1` isolates one dispatch); host read/write flushes
  first, so queue order matches program order. Every committed command
  buffer is tracked and checked on completion: an `Error` status (a GPU
  watchdog timeout or hang, a fault) panics with the NSError code /
  description and the kernels and grids the buffer held. Metal itself
  drops a failed buffer and every one after it silently, which made a grey
  clip with silent audio
  (`docs/runs/2026-12-11-warpbuild-mac-metal-real-weights`).
- **Attention under the watchdog**: an attention call is split into chunks
  of heads × row tiles, one command buffer each, bounded by
  `H3_METAL_ATTN_WORK` query-key MACs (default 2^31, ~1/100 of a 288p
  call); a whole 288p call (56 heads, 5.4k rows and keys, d 128) ran past a
  virtual Mac's GPU watchdog. No
  binding-size chunking for most ops (Metal buffers are far larger than
  WebGPU's), but `linear` and `head_split` keep the row-chunked path keyed
  off `device.max_buffer_length()`, with 256-byte-aligned `sub_range`
  bindings.
- **Weight-load abstraction**: kernels use a `LOAD_W(i)` macro; the Rust
  side stamps one function per storage (`fw_linear4_f32/_f16/_q8/_q4`,
  same for conv kernels) via `shaders::stamp_weight`. Conv weights are
  never quantized (host asserts).

## Kernel map

| MSL file | WGSL twin / notes |
| --- | --- |
| `common.metal` | shared helpers (activations, e4m3, e2m1, `div_rn`, `load_w_*`) |
| `elementwise.metal` | `elementwise.wgsl` ops 0–20 + trilinear default |
| `norm.metal` | `norm.wgsl` (rms / residual-rms / layer, gates, modulation) |
| `linear.metal` | `linear4.wgsl` (128×128 tiles, BK=16) |
| `head_split.metal` | `head_split.wgsl` (per-head RMS, rotate-half RoPE) |
| `attention.metal` | `fw_attention_sg` (default): a simdgroup per query row, 8 rows per 256-thread threadgroup, each lane 4 head dims as `float4` in registers, `simd_sum` scores, online softmax, K/V tiles of 16 keys in threadgroup memory; `fw_attention` (`H3_METAL_ATTN_V1=1`): `attention.wgsl`'s scalar online-softmax kernel, a thread per row, whose `qr[128]` / `acc[128]` live in memory (it hung a virtual Mac's GPU even chunked). Neither is flash3; head_dim ≤ 128 |
| `attn_qk8.metal` | `attn_qk8.wgsl` modes 0–4 |
| `attn_pv8.metal` | `attn_pv8.wgsl` (log2 scores, E4M3 P·V) |
| `vsa.metal` | `vsa_pool` + `vsa_coarse` (faithful port, threadgroup atomics + bitmask + threshold binary search) + `vsa_qk8` + new `fw_vsa_fine` (one thread per query row/head, online softmax over selected tiles; pv8 two-pass) |
| `conv2d.metal` / `conv3d.metal` / `conv3d_direct.metal` / `conv1d.metal` / `conv_transpose1d.metal` | the conv WGSL kernels, one file per kernel |
| `group_norm.metal` | `group_norm.wgsl` |
| `mx_nv.metal` | `fw_mx_act`, `fw_nv_amax` (CHUNK=4096 tree, no atomics), `fw_nv_act` |
| `box_rows.metal` | `box_rows.wgsl` |

VSA dense plans use the dense attention path plus the gated pooled branch
(`out += coarse[h][tile_of_row] · gate[h][token]`, elementwise op 20);
sparse plans use `fw_vsa_fine` plus the same gate add. The gate term is
the same op the dense path uses, run after the fine kernel (verified
equivalent to flash3's in-kernel gate add).

## Precision

- `h3 check --backend metal` tolerance is 1e-2 (same as WebGPU); the
  `h3-metal` conformance tests use 2e-3.
- f16 weight storage is ~5e-4 per weight and accumulates to ~1e-3 over a
  long reduction. Q8/Q4 dequantization is exact (same codes/scales as
  CPU). NVFP4/MXFP8 activation rounding matches the CPU reference
  (`bf16_round` / E4M3 saturation with ties-to-even).

## Known v1 limits

- Attention is `fw_attention_sg` (simdgroup online softmax), not flash3 —
  slower than the CUDA flash path, but correct; a fused flash3 port is
  future work.
- Convolutions are the direct/implicit-GEMM kernels, no Winograd.
- VSA selection is on-GPU (coarse), but the fine stage is one thread per
  (query row, head) rather than a fused flash kernel.
- No profiling yet (`profile_report` is the trait default).
- `h3 check --backend metal` has passed on a **virtual Mac only**: 205 /
  205 plain and 205 / 205 with `H3_METAL_ATTN_WORK=1` (every attention call
  chunked) on a WarpBuild macOS 26 VM (Apple M2 Pro (Virtual), a
  paravirtual GPU), and the first real-weights Metal clip ran there
  (h3-plug4 int4 streamed, 288p × 124: denoise 788 s, decode 330 s, 1447 s
  wall, 29.8 GB; `docs/runs/2026-12-11-warpbuild-mac-metal-real-weights`).
  It has not run on Apple Silicon hardware (`docs/nomac-test.md`), so Auto
  still never picks Metal and no speed claim is made.

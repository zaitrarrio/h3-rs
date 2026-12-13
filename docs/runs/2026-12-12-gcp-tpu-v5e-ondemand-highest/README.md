# TPU backend, every check pass and torch parity on a TPU (v5e, on-demand)

2026-12-12, Google Cloud project `fast-video-517513`. One Cloud TPU API node
`v5litepod-1` (TPU v5e, 15.7 GiB HBM), **on-demand**, us-south1-a, runtime
`v2-alpha-tpuv5-lite`, pip `libtpu` at PJRT C API 0.75 / StableHLO 1.12.2,
commit **`bcdd413`**: the emitter asks for `HIGHEST` precision on f32
`dot_general` / `convolution` (the run before it,
`2026-12-12-gcp-tpu-v5e-ondemand`, failed 74 f32 cases without it).

```bash
H3_TPU_PROVISIONING=STANDARD H3_TPU_HOURS=1 scripts/tpu/hunt.sh us-south1-a:v5litepod-1 …
```

Script start 17:25:51Z, results uploaded 17:38:15Z (build, five checker
passes, parity), then the VM deleted itself.

| pass | result | worst device case |
|---|---|---|
| `bf16` | **205 / 205** at 3e-2 | 1.53e-2 (`vsa tile64 d128 qk8 no-gate`; fast VAE 1.28e-2) |
| `bf16-sync` (`H3_TPU_SYNC=1`) | **205 / 205** | |
| `bf16-no-donate` (`H3_TPU_NO_DONATE=1`) | **205 / 205** | |
| `bf16-attn-rows-5` (`H3_TPU_ATTN_ROWS=5`) | **205 / 205** | |
| `f32` (`H3_TPU_PRECISION=f32`) | **205 / 205** at 2e-3 | 4.45e-5 (`tanh_clamp`); video VAE 2.3e-5, `linear 1100x1536x200` 2.8e-6, tiny DiT 2.7e-7 |
| torch parity (`parity.txt`) | **ok**, bf16 activations | video 5.11e-3, audio 5.80e-3 (tolerance 3e-2) |

The two `… LoRA changes the forward (CPU)` lines at 0.25 / 0.37 are CPU-side
checks that a branch moves the output, not device errors. Parity ran with
the platform default (bf16); f32 parity on a TPU was not run (the bridge's
f32 figure is 5.8e-7).

The f32 numbers are now the CPU reference's own band, as on CUDA: with
`HIGHEST` the TPU's f32 products are f32. The bf16 band matches the
bridge run (`2026-12-12-sandbox-xla-bridge-tpu`) and CUDA's.

Not covered: a v6e or v5p (this is v5e), more than one device
(`H3_TPU_DEVICE`), real weights, and any speed number (the cost of
`HIGHEST` on attention's f32 dots in bf16 mode is not measured).
